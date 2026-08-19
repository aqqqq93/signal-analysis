from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.signal import medfilt, savgol_filter, stft
import torch
from torch import nn

from ifnet_stage1.model import IFNetUNet, ModelConfig, soft_argmax_if


_SIMHEI = Path("C:/Windows/Fonts/simhei.ttf")
if _SIMHEI.exists():
    font_manager.fontManager.addfont(_SIMHEI)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class SignedIQConfig:
    fs: float = 256.0
    n_samples: int = 1024
    num_components: int = 3
    n_fft: int = 256
    hop_length: int = 4
    win_length: int = 128
    freq_min: float = -90.0
    freq_max: float = 90.0
    base_channels: int = 24
    depth: int = 3
    dropout: float = 0.06
    temperature: float = 0.08


def signed_iq_config_from_dict(data: dict[str, Any] | None) -> SignedIQConfig:
    data = data or {}
    defaults = SignedIQConfig()
    return SignedIQConfig(
        fs=float(data.get("fs", defaults.fs)),
        n_samples=int(data.get("n_samples", defaults.n_samples)),
        num_components=int(data.get("num_components", defaults.num_components)),
        n_fft=int(data.get("n_fft", defaults.n_fft)),
        hop_length=int(data.get("hop_length", defaults.hop_length)),
        win_length=int(data.get("win_length", defaults.win_length)),
        freq_min=float(data.get("freq_min", defaults.freq_min)),
        freq_max=float(data.get("freq_max", defaults.freq_max)),
        base_channels=int(data.get("base_channels", defaults.base_channels)),
        depth=int(data.get("depth", defaults.depth)),
        dropout=float(data.get("dropout", defaults.dropout)),
        temperature=float(data.get("temperature", defaults.temperature)),
    )


class SignedIQIFNet(nn.Module):
    """I/Q two-quadrature network that predicts signed IF ridge heatmaps."""

    def __init__(self, cfg: SignedIQConfig):
        super().__init__()
        self.cfg = cfg
        model_cfg = ModelConfig(
            base_channels=cfg.base_channels,
            depth=cfg.depth,
            dropout=cfg.dropout,
            temperature=cfg.temperature,
        )
        self.backbone = IFNetUNet(4, cfg.num_components, model_cfg)

    def forward(self, signal: torch.Tensor) -> dict[str, torch.Tensor]:
        features, frequency = complex_iq_features(signal, self.cfg)
        logits = self.backbone(features)
        pred_if, probs = soft_argmax_if(logits, frequency, self.cfg.temperature)
        return {
            "logits": logits,
            "pred_if_hz": pred_if,
            "ridge_probs": probs,
            "freq_grid_hz": frequency,
            "features": features,
        }


def complex_iq_features(
    signal: torch.Tensor,
    cfg: SignedIQConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    if signal.ndim != 2 or not torch.is_complex(signal):
        raise ValueError("Signed I/Q input must be a complex tensor [B, N].")
    window = torch.hann_window(cfg.win_length, device=signal.device, dtype=signal.real.dtype)
    spectrum = torch.stft(
        signal,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=True,
        return_complex=True,
        onesided=False,
    )
    spectrum = torch.fft.fftshift(spectrum, dim=1)
    frequency = torch.fft.fftshift(
        torch.fft.fftfreq(cfg.n_fft, d=1.0 / cfg.fs, device=signal.device)
    ).to(signal.real.dtype)
    mask = (frequency >= cfg.freq_min) & (frequency <= cfg.freq_max)
    spectrum = spectrum[:, mask]
    frequency = frequency[mask]
    magnitude = spectrum.abs().clamp_min(1.0e-7)
    log_magnitude = torch.log(magnitude)
    log_magnitude = _normalize_feature(log_magnitude)
    normalized = spectrum / magnitude
    phase_step = torch.zeros_like(magnitude)
    if magnitude.shape[-1] > 1:
        phase_step[..., 1:] = torch.angle(
            spectrum[..., 1:] * spectrum[..., :-1].conj()
        )
    phase_step = _normalize_feature(phase_step)
    features = torch.stack(
        [
            log_magnitude,
            normalized.real,
            normalized.imag,
            phase_step,
        ],
        dim=1,
    )
    return features.to(signal.real.dtype), frequency


def stabilize_signed_identities(if_hz: np.ndarray) -> np.ndarray:
    values = np.asarray(if_hz, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2:
        return values
    # Channel identities are learned with a single full-trajectory assignment.
    # Reassigning channels frame by frame is fundamentally ambiguous at an exact
    # crossing, so inference preserves network identity and only repairs spikes.
    stable = values.copy()
    for index, curve in enumerate(stable):
        median = medfilt(curve, kernel_size=5)
        residual = curve - median
        mad = float(np.median(np.abs(residual - np.median(residual)))) + 1.0e-6
        spikes = np.abs(residual) > max(4.0, 4.5 * 1.4826 * mad)
        stable[index, spikes] = median[spikes]
    if stable.shape[1] >= 11:
        window = min(11, stable.shape[1] if stable.shape[1] % 2 else stable.shape[1] - 1)
        stable = savgol_filter(stable, window_length=window, polyorder=3, axis=1).astype(np.float32)
    return stable


def infer_signed_iq(
    complex_signal: np.ndarray,
    source_fs: float,
    checkpoint: str | Path,
    output_dir: str | Path,
    device: torch.device | str,
    label: str = "雷达微多普勒",
) -> dict[str, Any]:
    target_device = torch.device(device)
    ckpt = torch.load(checkpoint, map_location=target_device, weights_only=False)
    cfg = signed_iq_config_from_dict(ckpt["model_cfg"])
    model = SignedIQIFNet(cfg).to(target_device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    values = np.asarray(complex_signal).reshape(-1).astype(np.complex64)
    duration = values.size / float(source_fs)
    source_axis = np.linspace(0.0, 1.0, values.size)
    target_axis = np.linspace(0.0, 1.0, cfg.n_samples)
    prepared = np.interp(target_axis, source_axis, values.real) + 1j * np.interp(
        target_axis, source_axis, values.imag
    )
    prepared = prepared - np.mean(prepared)
    prepared = prepared / max(float(np.sqrt(np.mean(np.abs(prepared) ** 2))), 1.0e-7)
    tensor = torch.from_numpy(prepared.astype(np.complex64)[None]).to(target_device)
    with torch.no_grad():
        out = model(tensor)
    model_if = out["pred_if_hz"][0].detach().cpu().numpy()
    physical_scale = (cfg.n_samples / cfg.fs) / duration
    raw_physical_if = model_if * physical_scale
    physical_if = stabilize_signed_identities(raw_physical_if)
    frame_axis = np.linspace(0.0, 1.0, physical_if.shape[-1])
    source_if = np.stack(
        [np.interp(source_axis, frame_axis, curve) for curve in physical_if],
        axis=0,
    ).astype(np.float32)
    confidence = out["ridge_probs"].amax(dim=2).mean(dim=-1)[0].detach().cpu().numpy()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "signed_if_hz.npy", source_if)
    metrics = {
        "checkpoint": str(checkpoint),
        "source_fs": float(source_fs),
        "source_samples": int(values.size),
        "source_duration_s": duration,
        "model_to_physical_hz": physical_scale,
        "num_components": cfg.num_components,
        "ridge_confidence": [float(value) for value in confidence],
        "if_min_hz": [float(np.min(curve)) for curve in source_if],
        "if_max_hz": [float(np.max(curve)) for curve in source_if],
        "raw_p95_step_hz": _p95_step(raw_physical_if),
        "stable_p95_step_hz": _p95_step(physical_if),
        "raw_second_difference_rms_hz": _second_difference_rms(raw_physical_if),
        "stable_second_difference_rms_hz": _second_difference_rms(physical_if),
        "signed_output": True,
        "iq_input": True,
    }
    (output / "signed_iq_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    save_signed_iq_plot(output / "signed_iq_result.png", values, source_fs, source_if, label)
    return {**metrics, "if_hz": source_if}


def save_signed_iq_plot(
    path: Path,
    signal: np.ndarray,
    fs: float,
    if_hz: np.ndarray,
    label: str,
) -> None:
    values = np.asarray(signal, dtype=np.complex64)
    n_fft = 512
    hop = max(1, n_fft // 16)
    frequency, centers, spectrum_complex = stft(
        values,
        fs=fs,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        return_onesided=False,
        boundary="zeros",
        padded=True,
    )
    order = np.argsort(frequency)
    frequency = frequency[order]
    spectrum = 20.0 * np.log10(np.abs(spectrum_complex[order]) + 1.0e-8)
    t = np.arange(values.size) / fs
    fig, ax = plt.subplots(figsize=(10.2, 5.0), constrained_layout=True)
    ax.pcolormesh(centers, frequency, spectrum, shading="auto", cmap="magma")
    for idx, curve in enumerate(if_hz):
        ax.plot(t, curve, "--", linewidth=1.5, label=f"有符号 IF {idx + 1}")
    ax.set_ylim(max(-100.0, -fs / 2.0), min(100.0, fs / 2.0))
    ax.set_xlabel("时间（s）")
    ax.set_ylabel("有符号频率（Hz）")
    ax.set_title(f"{label}｜I/Q 双通道有符号 IF")
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=180)
    plt.close(fig)


class SignedIQSimulator:
    def __init__(self, cfg: SignedIQConfig, seed: int = 0):
        self.cfg = cfg
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.u = torch.linspace(0.0, 1.0, cfg.n_samples)

    def generate_batch(
        self,
        batch_size: int,
        device: torch.device | str,
        scenarios: list[str] | None = None,
        snr_db: tuple[float, float] = (-3.0, 22.0),
    ) -> dict[str, torch.Tensor | list[str]]:
        signals = []
        curves = []
        names = []
        available = scenarios or ["rotating", "crossing", "tumbling", "coning"]
        for index in range(batch_size):
            scenario = available[index % len(available)] if scenarios else available[
                int(torch.randint(len(available), (), generator=self.generator))
            ]
            if_hz = self._make_curves(scenario)
            amplitude = self._make_amplitudes()
            phase0 = 2.0 * torch.pi * torch.rand(self.cfg.num_components, generator=self.generator)
            phase = 2.0 * torch.pi * torch.cumsum(if_hz / self.cfg.fs, dim=-1) + phase0[:, None]
            components = amplitude * torch.exp(1j * phase)
            clean = components.sum(dim=0)
            clutter = self._rand(0.0, 0.5) * torch.exp(
                1j * (2.0 * torch.pi * self._rand(-2.5, 2.5) * self.u)
            )
            clean = clean + clutter
            noise = torch.randn(clean.shape, generator=self.generator) + 1j * torch.randn(
                clean.shape, generator=self.generator
            )
            target_snr = self._rand(*snr_db)
            noise *= torch.sqrt(
                clean.abs().square().mean()
                / (10.0 ** (target_snr / 10.0) * noise.abs().square().mean().clamp_min(1.0e-8))
            )
            mixed = clean + noise
            mixed = mixed / mixed.abs().square().mean().sqrt().clamp_min(1.0e-7)
            signals.append(mixed.to(torch.complex64))
            curves.append(if_hz)
            names.append(scenario)
        target = torch.device(device)
        return {
            "signal": torch.stack(signals).to(target),
            "if_hz": torch.stack(curves).to(target),
            "scenario": names,
        }

    def _make_curves(self, scenario: str) -> torch.Tensor:
        q = self.cfg.num_components
        rate = self._rand(2.5, 7.0)
        depth = self._rand(18.0, 48.0)
        trend = self._rand(-10.0, 10.0) * (self.u - 0.5)
        if scenario == "rotating":
            return torch.stack(
                [
                    trend + depth * torch.sin(2.0 * torch.pi * rate * self.u + 2.0 * torch.pi * idx / q)
                    for idx in range(q)
                ]
            )
        if scenario == "crossing":
            base = depth * torch.sin(2.0 * torch.pi * rate * self.u)
            return torch.stack(
                [
                    base,
                    depth * torch.sin(2.0 * torch.pi * rate * self.u + 2.0 * torch.pi / 3.0),
                    -base + self._rand(-6.0, 6.0),
                ]
            )
        if scenario == "tumbling":
            carrier = self._rand(-8.0, 8.0)
            return torch.stack(
                [
                    carrier + (0.55 + 0.22 * idx) * depth * torch.sin(
                        2.0 * torch.pi * (rate + 0.25 * idx) * self.u + idx
                    )
                    for idx in range(q)
                ]
            )
        if scenario == "coning":
            return torch.stack(
                [
                    trend
                    + depth * (0.55 + 0.18 * idx) * torch.sin(
                        2.0 * torch.pi * rate * self.u + 2.0 * torch.pi * idx / q
                    )
                    + self._rand(2.0, 7.0) * torch.sin(4.0 * torch.pi * rate * self.u + idx)
                    for idx in range(q)
                ]
            )
        raise ValueError(f"Unknown signed-IQ scenario: {scenario}")

    def _make_amplitudes(self) -> torch.Tensor:
        rows = []
        for idx in range(self.cfg.num_components):
            base = self._rand(0.45, 1.15) * 10.0 ** (-self._rand(0.0, 8.0 * idx) / 20.0)
            envelope = base * (
                1.0
                + self._rand(0.05, 0.35)
                * torch.sin(
                    2.0 * torch.pi * self._rand(0.3, 2.0) * self.u
                    + self._rand(0.0, 2.0 * torch.pi)
                )
            )
            rows.append(envelope.clamp_min(0.02))
        return torch.stack(rows)

    def _rand(self, low: float, high: float) -> float:
        return float(torch.empty((), dtype=torch.float32).uniform_(low, high, generator=self.generator))


def _normalize_feature(values: torch.Tensor) -> torch.Tensor:
    mean = values.mean(dim=(-2, -1), keepdim=True)
    std = values.std(dim=(-2, -1), keepdim=True).clamp_min(1.0e-5)
    return (values - mean) / std


def _p95_step(values: np.ndarray) -> float:
    if values.shape[-1] < 2:
        return 0.0
    return float(np.percentile(np.abs(np.diff(values, axis=-1)), 95.0))


def _second_difference_rms(values: np.ndarray) -> float:
    if values.shape[-1] < 3:
        return 0.0
    second = np.diff(values, n=2, axis=-1)
    return float(np.sqrt(np.mean(np.square(second))))
