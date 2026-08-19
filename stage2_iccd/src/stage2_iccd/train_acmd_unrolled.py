from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from tqdm import trange

from ifnet_stage1.config import choose_device
from ifnet_stage1.simulation import SCENARIOS, ChirpSimulator, SimConfig

from .acmd_unrolled import ACMDUnrolledConfig, ACMDUnrolledRefiner, component_gap
from .differentiable_iccd import ICCDConfig
from .losses import reconstruction_snr_db
from .train_stage2 import masked_permutation_l1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scenario_weights(names: list[str]) -> dict[str, float]:
    selected = set(names)
    unknown = sorted(selected.difference(SCENARIOS))
    if unknown:
        raise ValueError(f"Unknown scenarios: {unknown}")
    return {name: (1.0 if name in selected else 0.0) for name in SCENARIOS}


def make_sim_config(args: argparse.Namespace, scenarios: list[str]) -> SimConfig:
    return SimConfig(
        n_samples=int(args.n_samples),
        num_components=int(args.num_components),
        active_components=int(args.active_components),
        snr_db_min=float(args.snr_db_min),
        snr_db_max=float(args.snr_db_max),
        scenario_weights=scenario_weights(scenarios),
        noise_types=getattr(args, "noise_types", None),
        scenario_params=getattr(args, "scenario_params", None),
    )


def make_model(args: argparse.Namespace, sim_cfg: SimConfig, device: torch.device) -> ACMDUnrolledRefiner:
    return ACMDUnrolledRefiner(
        ICCDConfig(
            fs=sim_cfg.fs,
            n_samples=sim_cfg.n_samples,
            amplitude_order=int(args.amplitude_order),
            alpha_init=float(args.alpha_init),
            freq_min=sim_cfg.freq_min,
            freq_max=sim_cfg.freq_max,
        ),
        ACMDUnrolledConfig(
            num_layers=int(args.num_layers),
            beta_init=float(args.beta_init),
            step_init=float(args.step_init),
            max_step=float(args.max_step),
            max_delta_hz=float(args.max_delta_hz),
            correction_mode=str(args.correction_mode),
            gate_channels=int(args.gate_channels),
            gate_bias_init=float(args.gate_bias_init),
            max_residual_hz=float(args.max_residual_hz),
            freq_min=sim_cfg.freq_min,
            freq_max=sim_cfg.freq_max,
        ),
        num_components=sim_cfg.num_components,
    ).to(device)


def make_initial_if(batch: dict[str, torch.Tensor], sim_cfg: SimConfig, noise_hz: float, smooth_kernel: int) -> torch.Tensor:
    noise = noise_hz * torch.randn_like(batch["if_hz"])
    if smooth_kernel > 1:
        pad = int(smooth_kernel) // 2
        noise = torch.nn.functional.avg_pool1d(
            noise.reshape(-1, 1, noise.shape[-1]),
            kernel_size=int(smooth_kernel),
            stride=1,
            padding=pad,
            count_include_pad=False,
        ).reshape_as(noise)
    return (batch["if_hz"] + noise).clamp(sim_cfg.freq_min, sim_cfg.freq_max)


def compute_train_loss(
    out: dict[str, torch.Tensor],
    initial_if: torch.Tensor,
    batch: dict[str, torch.Tensor],
    sim_cfg: SimConfig,
    if_weight: float,
    rec_weight: float,
    step_reg: float,
    identity_weight: float,
    residual_weight: float,
    protect_weight: float,
    protect_gap_hz: float,
    direction_weight: float,
    direction_min_delta_hz: float,
    small_gap_gate_weight: float,
    small_gap_gate_hz: float,
    jump_gate_weight: float,
    update_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    refined_if = out["refined_if_hz"]
    initial_mae = masked_permutation_l1(initial_if, batch["if_hz"], batch.get("active_mask"))
    refined_mae = masked_permutation_l1(refined_if, batch["if_hz"], batch.get("active_mask"))
    rec_mse = (out["reconstruction"] - batch["clean"]).pow(2).mean()
    step_penalty = torch.stack([item["delta_smooth_hz"].pow(2).mean() for item in out["acmd_history"]]).mean()
    applied_penalty = torch.stack([item["delta_applied_hz"].pow(2).mean() for item in out["acmd_history"]]).mean()
    gate_mean = torch.stack([item["gate"].mean() for item in out["acmd_history"]]).mean()
    residual_penalty = torch.stack([item["residual_hz"].pow(2).mean() for item in out["acmd_history"]]).mean()
    identity_penalty = identity_consistency(refined_if, initial_if)
    protected_update = protected_update_penalty(out["acmd_history"], initial_if, float(protect_gap_hz))
    direction_penalty, direction_flip_rate = delta_direction_penalty(
        out["acmd_history"],
        min_delta_hz=float(direction_min_delta_hz),
    )
    small_gap_gate = small_gap_gate_penalty(out["acmd_history"], float(small_gap_gate_hz))
    jump_gate = jump_gate_penalty(out["acmd_history"], update_mask)
    loss = (
        rec_weight * rec_mse
        + if_weight * (refined_mae / sim_cfg.fs)
        + step_reg * (step_penalty / (sim_cfg.fs**2))
        + identity_weight * (identity_penalty / sim_cfg.fs)
        + residual_weight * (torch.sqrt(residual_penalty + 1.0e-8) / sim_cfg.fs)
        + protect_weight * (protected_update / sim_cfg.fs)
        + direction_weight * (direction_penalty / sim_cfg.fs)
        + small_gap_gate_weight * small_gap_gate
        + jump_gate_weight * jump_gate
    )
    metrics = {
        "initial_if_mae_hz": float(initial_mae.detach().cpu()),
        "refined_if_mae_hz": float(refined_mae.detach().cpu()),
        "rec_mse": float(rec_mse.detach().cpu()),
        "rec_snr_db": float(reconstruction_snr_db(batch["clean"], out["reconstruction"]).mean().detach().cpu()),
        "delta_rms_hz": float(torch.sqrt(step_penalty.detach()).cpu()),
        "applied_delta_rms_hz": float(torch.sqrt(applied_penalty.detach()).cpu()),
        "gate_mean": float(gate_mean.detach().cpu()),
        "residual_rms_hz": float(torch.sqrt(residual_penalty.detach()).cpu()),
        "identity_hz": float(identity_penalty.detach().cpu()),
        "protected_update_hz": float(protected_update.detach().cpu()),
        "direction_penalty_hz": float(direction_penalty.detach().cpu()),
        "direction_flip_rate": float(direction_flip_rate.detach().cpu()),
        "small_gap_gate": float(small_gap_gate.detach().cpu()),
        "jump_gate": float(jump_gate.detach().cpu()),
    }
    return loss, metrics


def train(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    device = choose_device(str(args.device))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_scenarios = list(args.train_scenarios)
    sim_cfg = make_sim_config(args, train_scenarios)
    simulator = ChirpSimulator(sim_cfg, seed=int(args.seed))
    model = make_model(args, sim_cfg, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    config_payload = vars(args).copy()
    config_payload["train_scenarios"] = train_scenarios
    (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    history = []
    pbar = trange(1, int(args.steps) + 1, desc="acmd-unrolled")
    for step in pbar:
        model.train()
        batch = simulator.generate_batch(int(args.batch_size), device=device)
        initial_if = make_initial_if(batch, sim_cfg, float(args.init_noise_hz), int(args.init_smooth_kernel)).detach()
        update_mask = make_update_mask(batch, sim_cfg, int(args.jump_mask_radius_samples))
        out = model(batch["signal"], initial_if, update_mask=update_mask)
        loss, metrics = compute_train_loss(
            out,
            initial_if,
            batch,
            sim_cfg,
            if_weight=float(args.if_weight),
            rec_weight=float(args.rec_weight),
            step_reg=float(args.step_reg),
            identity_weight=float(args.identity_weight),
            residual_weight=float(args.residual_weight),
            protect_weight=float(args.protect_weight),
            protect_gap_hz=float(args.protect_gap_hz),
            direction_weight=float(args.direction_weight),
            direction_min_delta_hz=float(args.direction_min_delta_hz),
            small_gap_gate_weight=float(args.small_gap_gate_weight),
            small_gap_gate_hz=float(args.small_gap_gate_hz),
            jump_gate_weight=float(args.jump_gate_weight),
            update_mask=update_mask,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if float(args.grad_clip) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        optimizer.step()
        metrics["step"] = step
        metrics["loss"] = float(loss.detach().cpu())
        metrics["alpha"] = float(out["alpha"].detach().cpu())
        metrics["beta"] = [float(block.beta.detach().cpu()) for block in model.blocks]
        metrics["step_size"] = [float(block.step_size.detach().cpu()) for block in model.blocks]
        history.append(metrics)
        pbar.set_postfix(
            loss=f"{metrics['loss']:.4f}",
            init=f"{metrics['initial_if_mae_hz']:.2f}",
            refined=f"{metrics['refined_if_mae_hz']:.2f}",
        )
        if step % int(args.print_every) == 0 or step == int(args.steps):
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")

    torch.save(
        {
            "model": model.state_dict(),
            "config": config_payload,
            "step": int(args.steps),
        },
        run_dir / "latest.pt",
    )
    comparison = compare(model, args, device=device, output_dir=run_dir / "comparison")
    return {"run_dir": str(run_dir), "last": history[-1] if history else {}, "comparison": comparison}


@torch.no_grad()
def compare(
    trained_model: ACMDUnrolledRefiner,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = list(args.eval_scenarios)
    rows = []
    for scenario_idx, scenario in enumerate(scenarios):
        sim_cfg = make_sim_config(args, [scenario])
        simulator = ChirpSimulator(sim_cfg, seed=int(args.seed) + 5000 + scenario_idx)
        physics_args = argparse.Namespace(**vars(args))
        physics_args.correction_mode = "physics"
        physics = make_model(physics_args, sim_cfg, device)
        untrained = make_model(args, sim_cfg, device)
        trained_model.eval()
        physics.eval()
        untrained.eval()
        metric_rows = []
        for _ in range(int(args.eval_batches)):
            batch = simulator.generate_batch(int(args.eval_batch_size), device=device)
            initial_if = make_initial_if(batch, sim_cfg, float(args.init_noise_hz), int(args.init_smooth_kernel)).detach()
            update_mask = make_update_mask(batch, sim_cfg, int(args.jump_mask_radius_samples))
            initial_out = trained_model.iccd(batch["signal"], initial_if)
            physics_out = physics(batch["signal"], initial_if, update_mask=update_mask)
            untrained_out = untrained(batch["signal"], initial_if, update_mask=update_mask)
            trained_out = trained_model(batch["signal"], initial_if, update_mask=update_mask)
            trained_jump = jump_band_metrics(trained_out["refined_if_hz"], batch["if_hz"], batch, sim_cfg, batch.get("active_mask"))
            physics_jump = jump_band_metrics(physics_out["refined_if_hz"], batch["if_hz"], batch, sim_cfg, batch.get("active_mask"))
            metric_rows.append(
                {
                    "initial_if_mae_hz": float(masked_permutation_l1(initial_if, batch["if_hz"], batch.get("active_mask")).cpu()),
                    "physics_if_mae_hz": float(masked_permutation_l1(physics_out["refined_if_hz"], batch["if_hz"], batch.get("active_mask")).cpu()),
                    "untrained_if_mae_hz": float(masked_permutation_l1(untrained_out["refined_if_hz"], batch["if_hz"], batch.get("active_mask")).cpu()),
                    "trained_if_mae_hz": float(masked_permutation_l1(trained_out["refined_if_hz"], batch["if_hz"], batch.get("active_mask")).cpu()),
                    "initial_snr_db": float(reconstruction_snr_db(batch["clean"], initial_out["reconstruction"]).mean().cpu()),
                    "physics_snr_db": float(reconstruction_snr_db(batch["clean"], physics_out["reconstruction"]).mean().cpu()),
                    "untrained_snr_db": float(reconstruction_snr_db(batch["clean"], untrained_out["reconstruction"]).mean().cpu()),
                    "trained_snr_db": float(reconstruction_snr_db(batch["clean"], trained_out["reconstruction"]).mean().cpu()),
                    "physics_identity_hz": float(identity_consistency(physics_out["refined_if_hz"], initial_if).cpu()),
                    "untrained_identity_hz": float(identity_consistency(untrained_out["refined_if_hz"], initial_if).cpu()),
                    "trained_identity_hz": float(identity_consistency(trained_out["refined_if_hz"], initial_if).cpu()),
                    "trained_gate_mean": float(torch.stack([item["gate"].mean() for item in trained_out["acmd_history"]]).mean().cpu()),
                    "trained_direction_flip_rate": float(delta_direction_penalty(trained_out["acmd_history"])[1].cpu()),
                    "trained_small_gap_gate": float(small_gap_gate_penalty(trained_out["acmd_history"], float(args.small_gap_gate_hz)).cpu()),
                    "trained_jump_gate": float(jump_gate_penalty(trained_out["acmd_history"], update_mask).cpu()),
                    "physics_jump_band_mae_hz": float(physics_jump["jump_band_mae_hz"].cpu()),
                    "trained_jump_band_mae_hz": float(trained_jump["jump_band_mae_hz"].cpu()),
                    "physics_nonjump_mae_hz": float(physics_jump["nonjump_mae_hz"].cpu()),
                    "trained_nonjump_mae_hz": float(trained_jump["nonjump_mae_hz"].cpu()),
                }
            )
        row = {"scenario": scenario}
        for key in metric_rows[0]:
            row[key] = float(sum(item[key] for item in metric_rows) / len(metric_rows))
        row["trained_vs_initial_if_delta_hz"] = row["trained_if_mae_hz"] - row["initial_if_mae_hz"]
        row["trained_vs_physics_if_delta_hz"] = row["trained_if_mae_hz"] - row["physics_if_mae_hz"]
        row["trained_vs_untrained_if_delta_hz"] = row["trained_if_mae_hz"] - row["untrained_if_mae_hz"]
        row["trained_vs_physics_identity_delta_hz"] = row["trained_identity_hz"] - row["physics_identity_hz"]
        row["trained_vs_untrained_identity_delta_hz"] = row["trained_identity_hz"] - row["untrained_identity_hz"]
        rows.append(row)

    aggregate = {"scenario": "aggregate"}
    for key in rows[0]:
        if key != "scenario":
            aggregate[key] = float(sum(row[key] for row in rows) / len(rows))
    rows.append(aggregate)
    payload = {"rows": rows, "eval_batches": int(args.eval_batches), "eval_batch_size": int(args.eval_batch_size)}
    (output_dir / "acmd_unrolled_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output_dir / "acmd_unrolled_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="stage2_iccd/runs/acmd_unrolled_linear_poly_near")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--train-scenarios", nargs="+", default=["linear", "quadratic", "near_parallel"])
    parser.add_argument("--eval-scenarios", nargs="+", default=["linear", "quadratic", "cubic", "near_parallel", "sinusoidal_fm", "local_jump", "crossing", "tangent_or_overlap"])
    parser.add_argument("--n-samples", type=int, default=192)
    parser.add_argument("--num-components", type=int, default=2)
    parser.add_argument("--active-components", type=int, default=2)
    parser.add_argument("--snr-db-min", type=float, default=12.0)
    parser.add_argument("--snr-db-max", type=float, default=24.0)
    parser.add_argument("--amplitude-order", type=int, default=4)
    parser.add_argument("--alpha-init", type=float, default=0.5)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--beta-init", type=float, default=1.0e-3)
    parser.add_argument("--step-init", type=float, default=0.25)
    parser.add_argument("--max-step", type=float, default=0.8)
    parser.add_argument("--max-delta-hz", type=float, default=35.0)
    parser.add_argument("--correction-mode", choices=["physics", "gated_residual"], default="physics")
    parser.add_argument("--gate-channels", type=int, default=16)
    parser.add_argument("--gate-bias-init", type=float, default=1.25)
    parser.add_argument("--max-residual-hz", type=float, default=6.0)
    parser.add_argument("--init-noise-hz", type=float, default=8.0)
    parser.add_argument("--init-smooth-kernel", type=int, default=17)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--if-weight", type=float, default=0.08)
    parser.add_argument("--rec-weight", type=float, default=1.0)
    parser.add_argument("--step-reg", type=float, default=0.0005)
    parser.add_argument("--identity-weight", type=float, default=0.02)
    parser.add_argument("--residual-weight", type=float, default=0.0005)
    parser.add_argument("--protect-weight", type=float, default=0.0)
    parser.add_argument("--protect-gap-hz", type=float, default=24.0)
    parser.add_argument("--direction-weight", type=float, default=0.0)
    parser.add_argument("--direction-min-delta-hz", type=float, default=0.25)
    parser.add_argument("--small-gap-gate-weight", type=float, default=0.0)
    parser.add_argument("--small-gap-gate-hz", type=float, default=24.0)
    parser.add_argument("--jump-gate-weight", type=float, default=0.0)
    parser.add_argument("--jump-mask-radius-samples", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument("--eval-batches", type=int, default=6)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    args = parser.parse_args()
    result = train(args)
    print(json.dumps(result, indent=2))


def identity_consistency(refined_if: torch.Tensor, initial_if: torch.Tensor) -> torch.Tensor:
    if refined_if.shape[1] <= 1:
        return refined_if.new_tensor(0.0)
    return (time_slope(refined_if) - time_slope(initial_if)).abs().mean()


def protected_update_penalty(history: list[dict[str, torch.Tensor]], reference_if: torch.Tensor, gap_hz: float) -> torch.Tensor:
    if reference_if.shape[1] <= 1 or not history or gap_hz <= 0.0:
        return reference_if.new_tensor(0.0)
    penalties = []
    for item in history:
        gap = component_gap(item["if_hz"])
        small_gap_weight = (1.0 - gap / float(gap_hz)).clamp(0.0, 1.0).detach()
        penalties.append((small_gap_weight * item["delta_applied_hz"].abs()).mean())
    return torch.stack(penalties).mean()


def delta_direction_penalty(
    history: list[dict[str, torch.Tensor]],
    min_delta_hz: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(history) < 2:
        base = history[0]["delta_applied_hz"] if history else None
        zero = torch.tensor(0.0) if base is None else base.new_tensor(0.0)
        return zero, zero
    penalties = []
    flip_rates = []
    for prev, cur in zip(history[:-1], history[1:], strict=False):
        prev_delta = prev["delta_applied_hz"]
        cur_delta = cur["delta_applied_hz"]
        product = prev_delta * cur_delta
        active = (prev_delta.abs() > float(min_delta_hz)) & (cur_delta.abs() > float(min_delta_hz))
        scale = (prev_delta.abs() + cur_delta.abs()).detach().clamp_min(1.0)
        penalties.append((torch.relu(-product) / scale).masked_fill(~active, 0.0).mean())
        flip_rates.append((active & (product < 0.0)).to(dtype=prev_delta.dtype).mean())
    return torch.stack(penalties).mean(), torch.stack(flip_rates).mean()


def small_gap_gate_penalty(history: list[dict[str, torch.Tensor]], gap_hz: float) -> torch.Tensor:
    if not history or gap_hz <= 0.0:
        return torch.tensor(0.0)
    penalties = []
    for item in history:
        gap = component_gap(item["if_hz"])
        small_gap_weight = (1.0 - gap / float(gap_hz)).clamp(0.0, 1.0).detach()
        penalties.append((small_gap_weight * item["gate"]).mean())
    return torch.stack(penalties).mean()


def jump_gate_penalty(history: list[dict[str, torch.Tensor]], update_mask: torch.Tensor | None) -> torch.Tensor:
    if not history:
        return torch.tensor(0.0)
    if update_mask is None:
        return history[0]["gate"].new_tensor(0.0)
    jump_weight = (1.0 - update_mask.to(device=history[0]["gate"].device, dtype=history[0]["gate"].dtype)).detach()
    if float(jump_weight.sum().detach().cpu()) <= 0.0:
        return history[0]["gate"].new_tensor(0.0)
    penalties = [(jump_weight * item["gate"]).sum() / jump_weight.sum().clamp_min(1.0) for item in history]
    return torch.stack(penalties).mean()


def make_update_mask(batch: dict[str, torch.Tensor], sim_cfg: SimConfig, radius_samples: int) -> torch.Tensor | None:
    if radius_samples <= 0 or "jump_center" not in batch or "jump_valid" not in batch:
        return None
    centers = batch["jump_center"].to(dtype=torch.float32)
    valid = batch["jump_valid"].to(dtype=torch.bool)
    if centers.ndim != 2 or valid.ndim != 2:
        return None
    n_samples = int(sim_cfg.n_samples)
    u = torch.linspace(0.0, 1.0, n_samples, device=centers.device, dtype=centers.dtype)
    radius = float(radius_samples) / max(float(n_samples - 1), 1.0)
    jump_band = (u.view(1, 1, -1) - centers.unsqueeze(-1)).abs() <= radius
    jump_band = jump_band & valid.unsqueeze(-1)
    return (~jump_band).to(dtype=torch.float32)


def jump_band_metrics(
    pred_if: torch.Tensor,
    target_if: torch.Tensor,
    batch: dict[str, torch.Tensor],
    sim_cfg: SimConfig,
    active_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    band_mask = make_jump_band_mask(batch, sim_cfg, radius_samples=max(1, int(sim_cfg.n_samples * 0.035)))
    if band_mask is None:
        zero = pred_if.new_tensor(0.0)
        return {"jump_band_mae_hz": zero, "nonjump_mae_hz": zero}
    band_weight = band_mask.to(device=pred_if.device, dtype=pred_if.dtype)
    if active_mask is not None:
        band_weight = band_weight * active_mask.to(device=pred_if.device, dtype=pred_if.dtype).unsqueeze(-1)
    nonjump_weight = (1.0 - band_mask.to(device=pred_if.device, dtype=pred_if.dtype))
    if active_mask is not None:
        nonjump_weight = nonjump_weight * active_mask.to(device=pred_if.device, dtype=pred_if.dtype).unsqueeze(-1)
    abs_err = (pred_if - target_if).abs()
    return {
        "jump_band_mae_hz": weighted_mean(abs_err, band_weight),
        "nonjump_mae_hz": weighted_mean(abs_err, nonjump_weight),
    }


def make_jump_band_mask(batch: dict[str, torch.Tensor], sim_cfg: SimConfig, radius_samples: int) -> torch.Tensor | None:
    update_mask = make_update_mask(batch, sim_cfg, radius_samples)
    if update_mask is None:
        return None
    return update_mask <= 0.5


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    total = weights.sum()
    if float(total.detach().cpu()) <= 0.0:
        return values.new_tensor(0.0)
    return (values * weights).sum() / total.clamp_min(1.0)


def time_slope(if_hz: torch.Tensor) -> torch.Tensor:
    if if_hz.shape[-1] <= 1:
        return torch.zeros_like(if_hz)
    slope = torch.zeros_like(if_hz)
    slope[..., 0] = if_hz[..., 1] - if_hz[..., 0]
    slope[..., -1] = if_hz[..., -1] - if_hz[..., -2]
    if if_hz.shape[-1] > 2:
        slope[..., 1:-1] = 0.5 * (if_hz[..., 2:] - if_hz[..., :-2])
    return slope


if __name__ == "__main__":
    main()
