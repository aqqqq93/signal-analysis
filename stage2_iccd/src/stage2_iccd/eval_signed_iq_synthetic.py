from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from ifnet_stage1.config import choose_device
from ifnet_stage1.tf import sample_if_to_frames

from .signed_iq import (
    SignedIQIFNet,
    SignedIQSimulator,
    signed_iq_config_from_dict,
    stabilize_signed_identities,
)


@torch.no_grad()
def evaluate(
    checkpoint: str | Path,
    output_dir: str | Path,
    seed: int,
    batches: int,
    batch_size: int,
    device_name: str,
) -> dict:
    device = choose_device(device_name)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = signed_iq_config_from_dict(payload["model_cfg"])
    model = SignedIQIFNet(cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    simulator = SignedIQSimulator(cfg, seed=seed)
    scenarios = ["rotating", "crossing", "tumbling", "coning"]
    rows: list[dict[str, float | str]] = []
    for _ in range(batches):
        batch = simulator.generate_batch(
            batch_size,
            device=device,
            scenarios=scenarios,
            snr_db=(-4.0, 20.0),
        )
        out = model(batch["signal"])
        target = sample_if_to_frames(
            batch["if_hz"],
            out["pred_if_hz"].shape[-1],
            cfg.hop_length,
        ).detach().cpu().numpy()
        raw = out["pred_if_hz"].detach().cpu().numpy()
        for index, scenario in enumerate(batch["scenario"]):
            stable = stabilize_signed_identities(raw[index])
            raw_metrics = trajectory_metrics(raw[index], target[index])
            stable_metrics = trajectory_metrics(stable, target[index])
            rows.append(
                {
                    "scenario": str(scenario),
                    **{f"raw_{key}": value for key, value in raw_metrics.items()},
                    **{f"stable_{key}": value for key, value in stable_metrics.items()},
                }
            )
    metric_names = [key for key in rows[0] if key != "scenario"]
    aggregate = {key: float(np.mean([float(row[key]) for row in rows])) for key in metric_names}
    by_scenario = {}
    for scenario in scenarios:
        selected = [row for row in rows if row["scenario"] == scenario]
        by_scenario[scenario] = {
            key: float(np.mean([float(row[key]) for row in selected]))
            for key in metric_names
        }
    result = {
        "checkpoint": str(checkpoint),
        "evaluation_seed": int(seed),
        "sample_count": len(rows),
        "aggregate": aggregate,
        "by_scenario": by_scenario,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "signed_iq_synthetic_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def trajectory_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    best = None
    for permutation in itertools.permutations(range(target.shape[0])):
        aligned_target = target[list(permutation)]
        mae = float(np.mean(np.abs(prediction - aligned_target)))
        if best is None or mae < best[0]:
            best = (mae, aligned_target)
    assert best is not None
    mae, aligned = best
    separation = np.min(
        np.where(
            np.eye(aligned.shape[0], dtype=bool)[:, :, None],
            np.inf,
            np.abs(aligned[:, None, :] - aligned[None, :, :]),
        ),
        axis=1,
    )
    crossing = separation <= 9.0
    crossing_mae = (
        float(np.mean(np.abs(prediction - aligned)[crossing]))
        if np.any(crossing)
        else mae
    )
    error_second = np.diff(prediction - aligned, n=2, axis=-1)
    return {
        "if_mae_hz": mae,
        "crossing_mae_hz": crossing_mae,
        "p95_step_hz": float(np.percentile(np.abs(np.diff(prediction, axis=-1)), 95.0)),
        "identity_jitter_rms_hz": float(np.sqrt(np.mean(np.square(error_second)))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint,
        args.output_dir,
        seed=args.seed,
        batches=args.batches,
        batch_size=args.batch_size,
        device_name=args.device,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
