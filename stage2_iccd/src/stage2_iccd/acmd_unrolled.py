from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .differentiable_iccd import DifferentiableICCD, ICCDConfig


@dataclass
class ACMDUnrolledConfig:
    """Configuration for the experimental ACMD-style IF refinement path.

    This module is intentionally separate from the existing Stage2ICCDModel.
    It can be trained or evaluated as a side branch without changing the
    current P2.5/P3 pipeline.
    """

    num_layers: int = 2
    beta_init: float = 1.0e-3
    beta_min: float = 1.0e-8
    step_init: float = 0.35
    max_step: float = 1.0
    max_delta_hz: float = 45.0
    correction_mode: str = "physics"
    gate_channels: int = 16
    gate_bias_init: float = 1.25
    max_residual_hz: float = 6.0
    envelope_eps: float = 1.0e-6
    solve_jitter: float = 1.0e-6
    freq_min: float = 0.0
    freq_max: float | None = None


def acmd_unrolled_config_from_dict(data: dict | None) -> ACMDUnrolledConfig:
    data = data or {}
    return ACMDUnrolledConfig(
        num_layers=int(data.get("num_layers", 2)),
        beta_init=float(data.get("beta_init", 1.0e-3)),
        beta_min=float(data.get("beta_min", 1.0e-8)),
        step_init=float(data.get("step_init", 0.35)),
        max_step=float(data.get("max_step", 1.0)),
        max_delta_hz=float(data.get("max_delta_hz", 45.0)),
        correction_mode=str(data.get("correction_mode", "physics")),
        gate_channels=int(data.get("gate_channels", 16)),
        gate_bias_init=float(data.get("gate_bias_init", 1.25)),
        max_residual_hz=float(data.get("max_residual_hz", 6.0)),
        envelope_eps=float(data.get("envelope_eps", 1.0e-6)),
        solve_jitter=float(data.get("solve_jitter", 1.0e-6)),
        freq_min=float(data.get("freq_min", 0.0)),
        freq_max=float(data["freq_max"]) if data.get("freq_max") is not None else None,
    )


class ACMDIFUpdateBlock(nn.Module):
    """One differentiable ACMD-like IF update step.

    Classical ACMD first solves the demodulated quadrature envelopes a(t), b(t)
    under a current IF, then estimates the IF error by arctangent demodulation:

        delta_f = (a * b' - b * a') / (2*pi*(a^2 + b^2)).

    This block keeps that physics step, but makes the low-pass parameter beta
    and the update step size trainable.
    """

    def __init__(self, n_samples: int, fs: float, cfg: ACMDUnrolledConfig):
        super().__init__()
        self.n_samples = int(n_samples)
        self.fs = float(fs)
        self.cfg = cfg
        if cfg.correction_mode not in {"physics", "gated_residual"}:
            raise ValueError(f"Unknown ACMD correction mode: {cfg.correction_mode}")
        self.raw_beta = nn.Parameter(_inverse_softplus(torch.tensor(max(cfg.beta_init - cfg.beta_min, 1.0e-12))))
        step_ratio = min(max(float(cfg.step_init) / max(float(cfg.max_step), 1.0e-8), 1.0e-6), 1.0 - 1.0e-6)
        self.raw_step = nn.Parameter(_inverse_sigmoid(torch.tensor(step_ratio)))
        self.register_buffer("second_diff_gram", second_difference_gram(self.n_samples), persistent=False)
        if cfg.correction_mode == "gated_residual":
            self.gate_residual = ACMDGateResidualHead(
                hidden_channels=int(cfg.gate_channels),
                max_residual_hz=float(cfg.max_residual_hz),
                gate_bias_init=float(cfg.gate_bias_init),
            )
        else:
            self.gate_residual = None

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta) + float(self.cfg.beta_min)

    @property
    def step_size(self) -> torch.Tensor:
        return float(self.cfg.max_step) * torch.sigmoid(self.raw_step)

    def forward(
        self,
        if_hz: torch.Tensor,
        envelope_cos: torch.Tensor,
        envelope_sin: torch.Tensor,
        update_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if if_hz.shape != envelope_cos.shape or if_hz.shape != envelope_sin.shape:
            raise ValueError("IF and envelope tensors must all have shape [B,Q,N].")
        raw_delta = acmd_arctangent_delta_hz(envelope_cos, envelope_sin, fs=self.fs, eps=float(self.cfg.envelope_eps))
        smooth_delta = self.lowpass_delta(raw_delta)
        if self.cfg.max_delta_hz > 0.0:
            smooth_delta = float(self.cfg.max_delta_hz) * torch.tanh(smooth_delta / float(self.cfg.max_delta_hz))
        if update_mask is not None:
            smooth_delta = smooth_delta * update_mask.to(device=smooth_delta.device, dtype=smooth_delta.dtype)

        step = self.step_size.to(device=if_hz.device, dtype=if_hz.dtype)
        gate = torch.ones_like(smooth_delta)
        residual = torch.zeros_like(smooth_delta)
        if self.gate_residual is not None:
            gate_out = self.gate_residual(
                if_hz=if_hz,
                smooth_delta=smooth_delta,
                raw_delta=raw_delta,
                envelope_cos=envelope_cos,
                envelope_sin=envelope_sin,
                freq_min=float(self.cfg.freq_min),
                freq_max=self.cfg.freq_max,
            )
            gate = gate_out["gate"]
            residual = gate_out["residual_hz"]

        applied_delta = gate * step * smooth_delta + residual
        if update_mask is not None:
            applied_delta = applied_delta * update_mask.to(device=applied_delta.device, dtype=applied_delta.dtype)

        updated = if_hz - applied_delta
        updated = updated.clamp_min(float(self.cfg.freq_min))
        if self.cfg.freq_max is not None:
            updated = updated.clamp_max(float(self.cfg.freq_max))
        return {
            "updated_if_hz": updated,
            "delta_raw_hz": raw_delta,
            "delta_smooth_hz": smooth_delta,
            "delta_applied_hz": applied_delta,
            "gate": gate,
            "residual_hz": residual,
            "beta": self.beta,
            "step_size": self.step_size,
        }

    def lowpass_delta(self, delta_hz: torch.Tensor) -> torch.Tensor:
        bsz, num_components, n_samples = delta_hz.shape
        if n_samples != self.n_samples:
            raise ValueError(f"Expected {self.n_samples} samples, got {n_samples}.")
        dtd = self.second_diff_gram.to(device=delta_hz.device, dtype=delta_hz.dtype)
        eye = torch.eye(n_samples, device=delta_hz.device, dtype=delta_hz.dtype)
        lhs = eye + dtd / self.beta.to(device=delta_hz.device, dtype=delta_hz.dtype).clamp_min(float(self.cfg.beta_min))
        lhs = lhs + float(self.cfg.solve_jitter) * eye
        rhs = delta_hz.reshape(bsz * num_components, n_samples).unsqueeze(-1)
        solution = torch.linalg.solve(lhs.expand(bsz * num_components, -1, -1), rhs).squeeze(-1)
        return solution.reshape(bsz, num_components, n_samples)


class ACMDUnrolledRefiner(nn.Module):
    """Experimental ACMD-style unrolled IF refiner.

    The refiner repeatedly:
    1. runs the differentiable ICCD layer under the current IF,
    2. reconstructs demodulated envelopes from ICCD coefficients,
    3. applies an ACMD arctangent IF update.
    """

    def __init__(self, iccd_cfg: ICCDConfig, acmd_cfg: ACMDUnrolledConfig, num_components: int):
        super().__init__()
        self.iccd_cfg = iccd_cfg
        self.acmd_cfg = acmd_cfg
        self.num_components = int(num_components)
        self.iccd = DifferentiableICCD(iccd_cfg)
        self.blocks = nn.ModuleList(
            ACMDIFUpdateBlock(iccd_cfg.n_samples, iccd_cfg.fs, acmd_cfg)
            for _ in range(max(1, int(acmd_cfg.num_layers)))
        )

    def forward(
        self,
        signal: torch.Tensor,
        initial_if_hz: torch.Tensor,
        update_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        current_if = initial_if_hz
        history = []
        for block in self.blocks:
            iccd_out = self.iccd(signal, current_if)
            envelope_cos, envelope_sin = envelopes_from_iccd_coefficients(
                iccd_out["coefficients"],
                self.iccd.envelope_basis,
                num_components=current_if.shape[1],
            )
            update = block(current_if, envelope_cos, envelope_sin, update_mask=update_mask)
            current_if = update["updated_if_hz"]
            history.append(
                {
                    "if_hz": current_if,
                    "delta_raw_hz": update["delta_raw_hz"],
                    "delta_smooth_hz": update["delta_smooth_hz"],
                    "delta_applied_hz": update["delta_applied_hz"],
                    "gate": update["gate"],
                    "residual_hz": update["residual_hz"],
                    "beta": update["beta"],
                    "step_size": update["step_size"],
                }
            )

        final_out = self.iccd(signal, current_if)
        final_out.update(
            {
                "initial_if_hz": initial_if_hz,
                "refined_if_hz": current_if,
                "acmd_history": history,
            }
        )
        return final_out


class ACMDGateResidualHead(nn.Module):
    """Tiny correction head around the ACMD physics update.

    The head receives local IF geometry, ACMD delta, envelope strength, and
    component-gap features. It learns a gate in [0, 1] for how much of the
    ACMD update to trust and a small residual correction. The residual branch is
    initialized to zero so the module starts near the physics-only update.
    """

    def __init__(self, hidden_channels: int, max_residual_hz: float, gate_bias_init: float):
        super().__init__()
        self.max_residual_hz = float(max_residual_hz)
        hidden = max(4, int(hidden_channels))
        self.shared = nn.Sequential(
            nn.Conv1d(7, hidden, kernel_size=7, padding=3),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GroupNorm(1, hidden),
            nn.SiLU(),
        )
        self.gate_head = nn.Conv1d(hidden, 1, kernel_size=3, padding=1)
        self.residual_head = nn.Conv1d(hidden, 1, kernel_size=3, padding=1)
        nn.init.constant_(self.gate_head.bias, float(gate_bias_init))
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(
        self,
        if_hz: torch.Tensor,
        smooth_delta: torch.Tensor,
        raw_delta: torch.Tensor,
        envelope_cos: torch.Tensor,
        envelope_sin: torch.Tensor,
        freq_min: float,
        freq_max: float | None,
    ) -> dict[str, torch.Tensor]:
        bsz, num_components, n_samples = if_hz.shape
        freq_span = float(freq_max - freq_min) if freq_max is not None else float(if_hz.detach().amax().clamp_min(1.0))
        freq_span = max(freq_span, 1.0)
        signal_gap = component_gap(if_hz) / freq_span
        if_velocity = time_derivative(if_hz, fs=1.0) / 50.0
        envelope_amp = torch.sqrt(envelope_cos.pow(2) + envelope_sin.pow(2)).clamp_min(1.0e-8)
        envelope_log = torch.log1p(envelope_amp)
        envelope_log = envelope_log / envelope_log.detach().amax(dim=-1, keepdim=True).clamp_min(1.0)
        features = torch.stack(
            [
                (if_hz - float(freq_min)) / freq_span,
                smooth_delta / 50.0,
                raw_delta.clamp(-100.0, 100.0) / 100.0,
                signal_gap.clamp(0.0, 1.0),
                if_velocity.clamp(-2.0, 2.0),
                envelope_log,
                smooth_delta.abs().clamp(0.0, 80.0) / 80.0,
            ],
            dim=2,
        ).reshape(bsz * num_components, 7, n_samples)
        hidden = self.shared(features)
        gate = torch.sigmoid(self.gate_head(hidden)).reshape(bsz, num_components, n_samples)
        residual = self.max_residual_hz * torch.tanh(self.residual_head(hidden)).reshape(bsz, num_components, n_samples)
        return {"gate": gate, "residual_hz": residual}


def envelopes_from_iccd_coefficients(
    coefficients: torch.Tensor,
    envelope_basis: torch.Tensor,
    num_components: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if coefficients.ndim == 3:
        coefficients = coefficients.squeeze(-1)
    if coefficients.ndim != 2:
        raise ValueError(f"Expected coefficients [B, C], got {tuple(coefficients.shape)}")
    basis = envelope_basis.to(device=coefficients.device, dtype=coefficients.dtype)
    basis_cols = basis.shape[1]
    block_cols = basis_cols * 2
    expected = int(num_components) * block_cols
    if coefficients.shape[-1] != expected:
        raise ValueError(f"Expected {expected} coefficient columns, got {coefficients.shape[-1]}.")
    coeffs = coefficients.reshape(coefficients.shape[0], int(num_components), block_cols)
    cos_coeffs = coeffs[..., :basis_cols]
    sin_coeffs = coeffs[..., basis_cols:]
    envelope_cos = torch.einsum("np,bqp->bqn", basis, cos_coeffs)
    envelope_sin = torch.einsum("np,bqp->bqn", basis, sin_coeffs)
    return envelope_cos, envelope_sin


def acmd_arctangent_delta_hz(envelope_cos: torch.Tensor, envelope_sin: torch.Tensor, fs: float, eps: float) -> torch.Tensor:
    d_cos = time_derivative(envelope_cos, fs=fs)
    d_sin = time_derivative(envelope_sin, fs=fs)
    denom = envelope_cos.pow(2) + envelope_sin.pow(2)
    denom = denom.clamp_min(float(eps))
    return (envelope_cos * d_sin - envelope_sin * d_cos) / (2.0 * torch.pi * denom)


def time_derivative(values: torch.Tensor, fs: float) -> torch.Tensor:
    deriv = torch.zeros_like(values)
    if values.shape[-1] <= 1:
        return deriv
    deriv[..., 0] = (values[..., 1] - values[..., 0]) * float(fs)
    deriv[..., -1] = (values[..., -1] - values[..., -2]) * float(fs)
    if values.shape[-1] > 2:
        deriv[..., 1:-1] = (values[..., 2:] - values[..., :-2]) * (0.5 * float(fs))
    return deriv


def component_gap(if_hz: torch.Tensor) -> torch.Tensor:
    if if_hz.shape[1] <= 1:
        return torch.full_like(if_hz, 1.0e3)
    diffs = (if_hz.unsqueeze(2) - if_hz.unsqueeze(1)).abs()
    eye = torch.eye(if_hz.shape[1], device=if_hz.device, dtype=torch.bool).view(1, if_hz.shape[1], if_hz.shape[1], 1)
    diffs = diffs.masked_fill(eye, float("inf"))
    return diffs.amin(dim=2).nan_to_num(posinf=1.0e3)


def second_difference_gram(n_samples: int) -> torch.Tensor:
    if n_samples < 3:
        return torch.zeros((n_samples, n_samples), dtype=torch.float32)
    diff = torch.zeros((n_samples - 2, n_samples), dtype=torch.float32)
    row = torch.arange(n_samples - 2)
    diff[row, row] = 1.0
    diff[row, row + 1] = -2.0
    diff[row, row + 2] = 1.0
    return diff.transpose(0, 1).matmul(diff)


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(value).clamp_min(1.0e-12))


def _inverse_sigmoid(value: torch.Tensor) -> torch.Tensor:
    return torch.log(value / (1.0 - value))
