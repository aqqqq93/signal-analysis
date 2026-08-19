from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from tqdm import trange

from ifnet_stage1.config import choose_device, load_config
from ifnet_stage1.losses import (
    pairwise_ridge_nll,
    permutation_l1,
    permutation_slope_l1,
    second_difference_smoothness,
)
from ifnet_stage1.tf import sample_if_to_frames

from .signed_iq import SignedIQConfig, SignedIQIFNet, SignedIQSimulator, signed_iq_config_from_dict


def train_from_config(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = choose_device(str(config.get("device", "auto")))
    cfg = signed_iq_config_from_dict(config.get("model"))
    train_cfg = config["train"]
    run_dir = Path(config.get("run_dir", "stage2_iccd/runs/signed_iq"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    model = SignedIQIFNet(cfg).to(device)
    simulator = SignedIQSimulator(cfg, seed=seed)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 2.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-5)),
    )
    init_from = train_cfg.get("init_from")
    if init_from:
        checkpoint = torch.load(init_from, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        print(f"Initialized signed-IQ model from {init_from}.")
    steps = int(train_cfg.get("steps", 700))
    batch_size = int(train_cfg.get("batch_size", 8))
    history = []
    progress = trange(1, steps + 1, desc="signed-IQ")
    for step in progress:
        model.train()
        batch = simulator.generate_batch(
            batch_size,
            device=device,
            scenarios=train_cfg.get("scenarios"),
            snr_db=tuple(train_cfg.get("snr_db", (-3.0, 22.0))),
        )
        out = model(batch["signal"])
        target = sample_if_to_frames(
            batch["if_hz"],
            out["logits"].shape[-1],
            cfg.hop_length,
        )
        loss_nll = pairwise_ridge_nll(
            out["logits"],
            target,
            out["freq_grid_hz"],
            sigma_hz=float(train_cfg.get("ridge_sigma_hz", 2.5)),
        )
        loss_if = permutation_l1(out["pred_if_hz"], target)
        loss_slope = permutation_slope_l1(out["pred_if_hz"], target)
        loss_smooth = second_difference_smoothness(out["pred_if_hz"])
        loss_identity = identity_consistent_trajectory_loss(
            out["pred_if_hz"],
            target,
            fs=cfg.fs,
            crossing_band_hz=float(train_cfg.get("crossing_band_hz", 9.0)),
            crossing_boost=float(train_cfg.get("crossing_boost", 2.5)),
        )
        loss = (
            loss_nll
            + float(train_cfg.get("if_l1_weight", 0.20)) * loss_if / cfg.fs
            + float(train_cfg.get("slope_weight", 0.18)) * loss_slope
            + float(train_cfg.get("smooth_weight", 0.002)) * loss_smooth
            + float(train_cfg.get("identity_weight", 0.0)) * loss_identity
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
        optimizer.step()
        row = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "nll": float(loss_nll.detach().cpu()),
            "if_mae_hz": float(loss_if.detach().cpu()),
            "slope_mae_hz_per_frame": float(loss_slope.detach().cpu()),
            "identity_consistent_loss": float(loss_identity.detach().cpu()),
        }
        history.append(row)
        progress.set_postfix(loss=f"{row['loss']:.3f}", mae=f"{row['if_mae_hz']:.2f}")
        if step % int(train_cfg.get("print_every", 50)) == 0:
            validation = evaluate(model, simulator, cfg, device, int(train_cfg.get("val_batches", 8)), batch_size)
            row.update({f"val_{key}": value for key, value in validation.items()})
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        if step % int(train_cfg.get("save_every", 200)) == 0 or step == steps:
            torch.save(
                {
                    "step": step,
                    "config": config,
                    "model_cfg": asdict_signed(cfg),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                run_dir / "latest.pt",
            )
    return {"run_dir": str(run_dir), "last": history[-1]}


@torch.no_grad()
def evaluate(
    model: SignedIQIFNet,
    simulator: SignedIQSimulator,
    cfg: SignedIQConfig,
    device: torch.device,
    batches: int,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    rows = []
    for _ in range(batches):
        batch = simulator.generate_batch(batch_size, device=device)
        out = model(batch["signal"])
        target = sample_if_to_frames(batch["if_hz"], out["logits"].shape[-1], cfg.hop_length)
        rows.append(float(permutation_l1(out["pred_if_hz"], target).detach().cpu()))
    return {"if_mae_hz": float(np.mean(rows))}


def asdict_signed(cfg: SignedIQConfig) -> dict[str, Any]:
    return {name: getattr(cfg, name) for name in cfg.__dataclass_fields__}


def identity_consistent_trajectory_loss(
    pred_if: torch.Tensor,
    target_if: torch.Tensor,
    fs: float,
    crossing_band_hz: float,
    crossing_boost: float,
) -> torch.Tensor:
    """Use one permutation for position, velocity and curvature over the full track."""

    q = pred_if.shape[1]
    permutations = list(itertools.permutations(range(q)))
    pair_distance = torch.abs(target_if[:, :, None, :] - target_if[:, None, :, :])
    eye = torch.eye(q, device=target_if.device, dtype=torch.bool)[None, :, :, None]
    pair_distance = pair_distance.masked_fill(eye, float("inf"))
    nearest = pair_distance.min(dim=2).values
    crossing_weight = 1.0 + float(crossing_boost) * torch.exp(
        -0.5 * (nearest / max(float(crossing_band_hz), 1.0e-6)).pow(2)
    )
    costs = []
    for permutation in permutations:
        aligned = target_if[:, permutation, :]
        weight = crossing_weight[:, permutation, :]
        position = ((pred_if - aligned).abs() * weight).mean(dim=(1, 2)) / float(fs)
        velocity = (
            (torch.diff(pred_if, dim=-1) - torch.diff(aligned, dim=-1)).abs()
            * 0.5
            * (weight[..., 1:] + weight[..., :-1])
        ).mean(dim=(1, 2))
        if pred_if.shape[-1] >= 3:
            pred_acceleration = torch.diff(pred_if, n=2, dim=-1)
            target_acceleration = torch.diff(aligned, n=2, dim=-1)
            acceleration = (
                (pred_acceleration - target_acceleration).abs()
                * weight[..., 1:-1]
            ).mean(dim=(1, 2))
        else:
            acceleration = torch.zeros_like(position)
        costs.append(position + 0.65 * velocity + 0.35 * acceleration)
    return torch.stack(costs, dim=1).min(dim=1).values.mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage2_iccd/configs/signed_iq_radar_v1.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.steps is not None:
        config["train"]["steps"] = args.steps
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.run_dir is not None:
        config["run_dir"] = args.run_dir
    print(json.dumps(train_from_config(config), indent=2))


if __name__ == "__main__":
    main()
