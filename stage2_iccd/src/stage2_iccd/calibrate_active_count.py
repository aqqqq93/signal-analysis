"""Post-hoc calibration for the active-count gating stack.

Two tools:
1. ``fit-temperature``: fit a scalar temperature on held-out simulated batches
   so the primary model's confidence is calibrated before it gates the middle
   specialist takeover.
2. ``scan-thresholds``: offline scan of ``middle_min_primary_confidence`` from a
   per-sample CSV produced by ``eval_active_count`` on a calibration seed, so no
   blind seed is ever touched when picking the takeover threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ifnet_stage1.config import choose_device
from ifnet_stage1.simulation import ChirpSimulator, sim_config_from_dict
from ifnet_stage1.tf import feature_channels, log_spectrogram, stft_config_from_dict

from .active_count import (
    ActiveCountClassifier,
    active_count_config_from_dict,
    active_count_labels,
    active_count_names,
    expected_calibration_error,
)


@torch.no_grad()
def _collect_logits(
    checkpoint: str | Path,
    calibration_seed: int,
    batches: int,
    batch_size: int,
    device_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = choose_device(device_name)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    stft_cfg = stft_config_from_dict(cfg["stft"])
    model_cfg = active_count_config_from_dict(ckpt.get("model_cfg", cfg.get("active_count")))
    names = active_count_names(
        model_cfg.num_classes,
        include_reject_class=model_cfg.include_reject_class,
    )
    model = ActiveCountClassifier(feature_channels(stft_cfg), model_cfg, num_classes=len(names)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sim_cfg = sim_config_from_dict(cfg["data"])
    # Private generator: deterministic given the seed, independent of global RNG.
    simulator = ChirpSimulator(sim_cfg, seed=int(calibration_seed))
    logits_all = []
    labels_all = []
    for _ in range(batches):
        batch = simulator.generate_batch(batch_size, device=device)
        feats, _ = log_spectrogram(batch["signal"], stft_cfg, sim_cfg.fs)
        labels = active_count_labels(
            batch["active_mask"],
            num_classes=len(names),
            include_reject_class=model_cfg.include_reject_class,
        )
        logits_all.append(model(feats).detach())
        labels_all.append(labels.detach())
    return torch.cat(logits_all), torch.cat(labels_all)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Grid-search the NLL-optimal scalar temperature (convex in practice)."""

    grid = np.linspace(0.5, 5.0, 451)
    nll = [
        float(F.cross_entropy(logits / float(temp), labels).cpu())
        for temp in grid
    ]
    best = int(np.argmin(nll))
    temperature = float(grid[best])
    baseline = int(np.argmin(np.abs(grid - 1.0)))
    probs_before = torch.softmax(logits, dim=1)
    probs_after = torch.softmax(logits / temperature, dim=1)
    return {
        "temperature": temperature,
        "nll_before": float(nll[baseline]),
        "nll_after": float(nll[best]),
        "ece_before": expected_calibration_error(probs_before, labels),
        "ece_after": expected_calibration_error(probs_after, labels),
    }


def _gated_predictions(
    rows: list[dict[str, str]],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truths = []
    preds = []
    in_domain = []
    for row in rows:
        truth = int(row["true_label"])
        primary_pred = int(row["primary_pred"])
        primary_conf = float(row["primary_confidence"])
        middle_pred = row["middle_pred"]
        use_middle = (
            middle_pred != ""
            and 2 <= primary_pred <= 5
            and primary_conf >= threshold
        )
        truths.append(truth)
        preds.append(int(middle_pred) if use_middle else primary_pred)
        in_domain.append(row["kind"] == "in_domain")
    return np.asarray(truths), np.asarray(preds), np.asarray(in_domain)


def scan_thresholds(
    csv_path: str | Path,
    grid: list[float],
) -> list[dict[str, Any]]:
    with Path(csv_path).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    results = []
    for threshold in grid:
        truths, preds, in_domain = _gated_predictions(rows, float(threshold))
        correct = truths == preds
        both_counts = (truths > 0) & (preds > 0)
        within_one = correct | (both_counts & (np.abs(truths - preds) <= 1))
        middle = in_domain & (truths >= 2) & (truths <= 5)
        ood = ~in_domain
        results.append(
            {
                "threshold": float(threshold),
                "overall_accuracy_indomain": float(correct[in_domain].mean()),
                "within_one_strict_indomain": float(within_one[in_domain].mean()),
                "k2_to_k5_accuracy": float(correct[middle].mean()) if middle.any() else float("nan"),
                "k1_accuracy_indomain": float(correct[in_domain & (truths == 1)].mean()),
                "k6_accuracy_indomain": float(correct[in_domain & (truths == 6)].mean()),
                "ood_reject_recall": float((preds[ood] == 0).mean()) if ood.any() else float("nan"),
                "takeover_rate_indomain": float(
                    (preds[in_domain] != np.asarray([int(r["primary_pred"]) for r in rows])[in_domain]).mean()
                ),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit-temperature")
    fit.add_argument("--checkpoint", required=True)
    fit.add_argument("--calibration-seed", type=int, required=True)
    fit.add_argument("--batches", type=int, default=24)
    fit.add_argument("--batch-size", type=int, default=20)
    fit.add_argument("--device", default="auto")
    fit.add_argument("--out-json", required=True)

    scan = sub.add_parser("scan-thresholds")
    scan.add_argument("--per-sample-csv", required=True)
    scan.add_argument("--grid", nargs="*", type=float, default=[0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
    scan.add_argument("--out-json", required=True)

    args = parser.parse_args()
    if args.command == "fit-temperature":
        logits, labels = _collect_logits(
            args.checkpoint, args.calibration_seed, args.batches, args.batch_size, args.device
        )
        result = fit_temperature(logits, labels)
        result.update(
            {
                "checkpoint": str(args.checkpoint),
                "calibration_seed": int(args.calibration_seed),
                "samples": int(labels.numel()),
            }
        )
    else:
        result = {
            "per_sample_csv": str(args.per_sample_csv),
            "scan": scan_thresholds(args.per_sample_csv, args.grid),
        }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
