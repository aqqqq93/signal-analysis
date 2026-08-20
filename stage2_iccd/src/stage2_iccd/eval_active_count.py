from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ifnet_stage1.config import choose_device
from ifnet_stage1.simulation import SCENARIOS, ChirpSimulator, sim_config_from_dict
from ifnet_stage1.tf import feature_channels, log_spectrogram, stft_config_from_dict

from .active_count import (
    ActiveCountClassifier,
    active_count_config_from_dict,
    active_count_labels,
    active_count_names,
    active_count_metrics,
)
from .eval_scenarios import parse_noise_types
from .train_active_count import inject_ood_samples, set_seed


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint: str | Path,
    output_dir: str | Path,
    device_name: str = "auto",
    scenarios: list[str] | None = None,
    active_components: list[int] | None = None,
    batches: int = 16,
    batch_size: int = 8,
    data_overrides: dict[str, Any] | None = None,
    evaluation_seed: int | None = None,
    middle_checkpoint: str | Path | None = None,
    endpoint_confidence_threshold: float = 0.0,
    middle_min_primary_confidence: float = 0.0,
    primary_temperature: float = 1.0,
) -> dict[str, Any]:
    device = choose_device(device_name)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    base_seed = int(cfg.get("seed", 0)) if evaluation_seed is None else int(evaluation_seed)
    # OOD injection draws from the global RNG; seed it so blind runs are reproducible.
    set_seed(base_seed + 555)
    stft_cfg = stft_config_from_dict(cfg["stft"])
    model_cfg = active_count_config_from_dict(ckpt.get("model_cfg", cfg.get("active_count")))
    names = tuple(
        ckpt.get(
            "active_count_names",
            active_count_names(
                model_cfg.num_classes,
                include_reject_class=model_cfg.include_reject_class,
            ),
        )
    )
    model = ActiveCountClassifier(feature_channels(stft_cfg), model_cfg, num_classes=len(names)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    middle_model = None
    if middle_checkpoint is not None:
        middle_ckpt = torch.load(middle_checkpoint, map_location=device, weights_only=False)
        middle_cfg = active_count_config_from_dict(
            middle_ckpt.get("model_cfg", middle_ckpt["config"].get("active_count"))
        )
        middle_names = tuple(
            middle_ckpt.get(
                "active_count_names",
                active_count_names(
                    middle_cfg.num_classes,
                    include_reject_class=middle_cfg.include_reject_class,
                ),
            )
        )
        if middle_names != names:
            raise ValueError("Primary and middle-specialist class names do not match.")
        middle_model = ActiveCountClassifier(
            feature_channels(stft_cfg),
            middle_cfg,
            num_classes=len(names),
        ).to(device)
        middle_model.load_state_dict(middle_ckpt["model"])
        middle_model.eval()

    selected_scenarios = scenarios or ["linear", "quadratic", "cubic"]
    selected_active = active_components or [1, 2]
    rows = []
    sample_records: list[dict[str, Any]] = []
    for active in tqdm(selected_active, desc="active-count-eval"):
        for scenario in selected_scenarios:
            sim_data = dict(cfg["data"])
            if data_overrides:
                sim_data.update(data_overrides)
            sim_data["active_components"] = int(active)
            configured = list(dict(sim_data.get("scenario_weights", {})).keys())
            scenario_names = tuple(dict.fromkeys([*SCENARIOS, *configured, scenario]))
            sim_data["scenario_weights"] = {name: (1.0 if name == scenario else 0.0) for name in scenario_names}
            sim_cfg = sim_config_from_dict(sim_data)
            # Per-cell seed formula kept verbatim for frozen-blind reproducibility.
            simulator = ChirpSimulator(
                sim_cfg,
                seed=base_seed + 7000 + active * 97 + len(rows),
            )
            metric_rows = []
            losses = []
            for _ in range(batches):
                batch = simulator.generate_batch(batch_size, device=device)
                feats, _ = log_spectrogram(batch["signal"], stft_cfg, sim_cfg.fs)
                labels = active_count_labels(
                    batch["active_mask"],
                    num_classes=len(names),
                    include_reject_class=model_cfg.include_reject_class,
                )
                primary_logits = model(feats)
                middle_logits = middle_model(feats) if middle_model is not None else None
                logits = hybrid_middle_logits(
                    primary_logits,
                    middle_logits,
                    include_reject_class=model_cfg.include_reject_class,
                    endpoint_confidence_threshold=endpoint_confidence_threshold,
                    middle_min_primary_confidence=middle_min_primary_confidence,
                    primary_temperature=primary_temperature,
                )
                losses.append(F.cross_entropy(logits, labels).detach())
                metric_rows.append(active_count_metrics(logits, labels, names=names))
                primary_probs = torch.softmax(primary_logits, dim=1)
                primary_conf, primary_pred = primary_probs.max(dim=1)
                sample_records.append(
                    {
                        "scenario": scenario,
                        "active_components": int(active),
                        "kind": "in_domain",
                        "labels": labels.detach().cpu(),
                        "preds": logits.argmax(dim=1).detach().cpu(),
                        "confs": torch.softmax(logits, dim=1).max(dim=1).values.detach().cpu(),
                        "primary_preds": primary_pred.detach().cpu(),
                        "primary_confs": primary_conf.detach().cpu(),
                        "middle_preds": (
                            middle_logits.argmax(dim=1).detach().cpu() if middle_logits is not None else None
                        ),
                    }
                )
            row = {
                "scenario": scenario,
                "active_components": int(active),
                "loss": float(torch.stack(losses).mean().cpu()),
            }
            for key in metric_rows[0]:
                values = [item[key] for item in metric_rows]
                row[key] = float(np.nanmean(values)) if not all(np.isnan(value) for value in values) else float("nan")
            rows.append(row)

    if model_cfg.include_reject_class:
        sim_data = dict(cfg["data"])
        sim_cfg = sim_config_from_dict(sim_data)
        simulator = ChirpSimulator(sim_cfg, seed=base_seed + 99001)
        metric_rows = []
        losses = []
        for _ in range(batches):
            batch = simulator.generate_batch(batch_size, device=device)
            inject_ood_samples(batch, probability=1.0, simulator=simulator)
            feats, _ = log_spectrogram(batch["signal"], stft_cfg, sim_cfg.fs)
            labels = active_count_labels(
                batch["active_mask"],
                num_classes=len(names),
                include_reject_class=True,
            )
            primary_logits = model(feats)
            middle_logits = middle_model(feats) if middle_model is not None else None
            logits = hybrid_middle_logits(
                primary_logits,
                middle_logits,
                include_reject_class=model_cfg.include_reject_class,
                endpoint_confidence_threshold=endpoint_confidence_threshold,
                middle_min_primary_confidence=middle_min_primary_confidence,
                primary_temperature=primary_temperature,
            )
            losses.append(F.cross_entropy(logits, labels).detach())
            metric_rows.append(active_count_metrics(logits, labels, names=names))
            primary_probs = torch.softmax(primary_logits, dim=1)
            primary_conf, primary_pred = primary_probs.max(dim=1)
            sample_records.append(
                {
                    "scenario": "ood_reject",
                    "active_components": 0,
                    "kind": "ood",
                    "labels": labels.detach().cpu(),
                    "preds": logits.argmax(dim=1).detach().cpu(),
                    "confs": torch.softmax(logits, dim=1).max(dim=1).values.detach().cpu(),
                    "primary_preds": primary_pred.detach().cpu(),
                    "primary_confs": primary_conf.detach().cpu(),
                    "middle_preds": (
                        middle_logits.argmax(dim=1).detach().cpu() if middle_logits is not None else None
                    ),
                }
            )
        ood_row = {
            "scenario": "ood_reject",
            "active_components": 0,
            "loss": float(torch.stack(losses).mean().cpu()),
        }
        for key in metric_rows[0]:
            values = [item[key] for item in metric_rows]
            ood_row[key] = float(np.nanmean(values)) if not all(np.isnan(value) for value in values) else float("nan")
        rows.append(ood_row)

    metric_keys = [key for key in rows[0] if key not in {"scenario", "active_components"}]
    # "aggregate" averages in-domain rows only (matches the reported blind protocol);
    # the OOD row is reported separately and never dilutes in-domain metrics.
    in_domain_rows = [row for row in rows if row["scenario"] != "ood_reject"]
    aggregate = {"scenario": "aggregate", "active_components": -1}
    for key in metric_keys:
        aggregate[key] = float(np.nanmean([row[key] for row in in_domain_rows]))
    rows.append(aggregate)
    if any(row["scenario"] == "ood_reject" for row in rows):
        aggregate_all = {"scenario": "aggregate_with_ood", "active_components": -2}
        for key in metric_keys:
            aggregate_all[key] = float(np.nanmean([row[key] for row in rows if row["scenario"] != "aggregate"]))
        rows.append(aggregate_all)

    pooled = _pooled_summary(
        sample_records,
        include_reject_class=model_cfg.include_reject_class,
    )
    confusion = _confusion_matrix(sample_records, num_classes=len(names))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "active_count_confusion.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *names])
        for idx, name in enumerate(names):
            writer.writerow([name, *confusion[idx].tolist()])
    with (out_dir / "active_count_per_sample.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_id",
                "scenario",
                "active_components",
                "kind",
                "true_label",
                "pred_label",
                "confidence",
                "primary_pred",
                "primary_confidence",
                "middle_pred",
            ]
        )
        sample_id = 0
        for rec in sample_records:
            middle_preds = rec.get("middle_preds")
            middle_list = middle_preds.tolist() if middle_preds is not None else [""] * rec["labels"].numel()
            for truth, pred, conf, p_pred, p_conf, m_pred in zip(
                rec["labels"].tolist(),
                rec["preds"].tolist(),
                rec["confs"].tolist(),
                rec["primary_preds"].tolist(),
                rec["primary_confs"].tolist(),
                middle_list,
            ):
                writer.writerow(
                    [
                        sample_id,
                        rec["scenario"],
                        rec["active_components"],
                        rec["kind"],
                        int(truth),
                        int(pred),
                        f"{conf:.6f}",
                        int(p_pred),
                        f"{p_conf:.6f}",
                        int(m_pred) if m_pred != "" else "",
                    ]
                )
                sample_id += 1
    payload = {
        "checkpoint": str(checkpoint),
        "batches": batches,
        "batch_size": batch_size,
        "data_overrides": data_overrides or {},
        "evaluation_seed": evaluation_seed,
        "middle_checkpoint": str(middle_checkpoint) if middle_checkpoint is not None else None,
        "endpoint_confidence_threshold": float(endpoint_confidence_threshold),
        "middle_min_primary_confidence": float(middle_min_primary_confidence),
        "primary_temperature": float(primary_temperature),
        "pooled": pooled,
        "rows": rows,
    }
    (out_dir / "active_count_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "active_count_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return payload


def _confusion_matrix(records: list[dict[str, Any]], num_classes: int) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for rec in records:
        for truth, pred in zip(rec["labels"].tolist(), rec["preds"].tolist()):
            matrix[int(truth), int(pred)] += 1
    return matrix


def _pooled_summary(records: list[dict[str, Any]], include_reject_class: bool) -> dict[str, Any]:
    """Pooled per-sample metrics; unlike row means, every sample weighs equally."""

    def _stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.cat([rec["labels"] for rec in sub]).long()
        preds = torch.cat([rec["preds"] for rec in sub]).long()
        confs = torch.cat([rec["confs"] for rec in sub]).float()
        correct = preds == labels
        if include_reject_class:
            both_counts = (preds > 0) & (labels > 0)
            within_one = correct | (both_counts & ((preds - labels).abs() <= 1))
        else:
            within_one = (preds - labels).abs() <= 1
        return {
            "samples": int(labels.numel()),
            "accuracy": float(correct.float().mean()),
            "within_one_accuracy_strict": float(within_one.float().mean()),
            "mean_confidence": float(confs.mean()),
        }

    in_domain = [rec for rec in records if rec["kind"] == "in_domain"]
    ood = [rec for rec in records if rec["kind"] == "ood"]
    summary: dict[str, Any] = {
        "in_domain": _stats(in_domain),
        "definitions": {
            "within_one_accuracy_strict": "reject is not ordinal: reject<->active_1 counts as a miss",
            "k2_to_k5": "pooled over in-domain samples whose true count label is 2..5",
        },
    }
    if include_reject_class and in_domain:
        labels = torch.cat([rec["labels"] for rec in in_domain]).long()
        preds = torch.cat([rec["preds"] for rec in in_domain]).long()
        middle = (labels >= 2) & (labels <= 5)
        if bool(middle.any()):
            mid_correct = preds[middle] == labels[middle]
            mid_within_one = mid_correct | ((preds[middle] > 0) & ((preds[middle] - labels[middle]).abs() <= 1))
            summary["k2_to_k5"] = {
                "samples": int(middle.sum()),
                "accuracy": float(mid_correct.float().mean()),
                "within_one_accuracy_strict": float(mid_within_one.float().mean()),
                "to_reject_rate": float((preds[middle] == 0).float().mean()),
            }
        summary["in_domain_to_reject_rate"] = float((preds == 0).float().mean())
    if ood and include_reject_class:
        ood_preds = torch.cat([rec["preds"] for rec in ood]).long()
        summary["ood_reject_recall"] = float((ood_preds == 0).float().mean())
    return summary


def hybrid_middle_logits(
    primary_logits: torch.Tensor,
    middle_logits: torch.Tensor | None,
    include_reject_class: bool,
    endpoint_confidence_threshold: float = 0.0,
    middle_min_primary_confidence: float = 0.0,
    primary_temperature: float = 1.0,
) -> torch.Tensor:
    if middle_logits is None:
        return primary_logits
    # Temperature scales ONLY the gating confidence; returned logits are untouched.
    probabilities = torch.softmax(primary_logits / max(float(primary_temperature), 1.0e-3), dim=1)
    confidence, prediction = probabilities.max(dim=1)
    count = prediction if include_reject_class else prediction + 1
    use_middle = (
        (count >= 2)
        & (count <= 5)
        & (confidence >= float(middle_min_primary_confidence))
    )
    if endpoint_confidence_threshold > 0.0:
        uncertain_endpoint = (
            ((count == 1) | (count == 6))
            & (confidence < float(endpoint_confidence_threshold))
        )
        use_middle = use_middle | uncertain_endpoint
    return torch.where(use_middle[:, None], middle_logits, primary_logits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--active-components", nargs="*", type=int, default=None)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--snr-db-min", type=float, default=None)
    parser.add_argument("--snr-db-max", type=float, default=None)
    parser.add_argument("--noise-types-json", default=None)
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=None,
        help="Checkpoint-independent seed for fair blind comparisons.",
    )
    parser.add_argument("--middle-checkpoint", default=None)
    parser.add_argument("--endpoint-confidence-threshold", type=float, default=0.0)
    parser.add_argument("--middle-min-primary-confidence", type=float, default=0.0)
    parser.add_argument(
        "--primary-temperature",
        type=float,
        default=1.0,
        help="Calibrated temperature applied ONLY to the gating confidence.",
    )
    parser.add_argument(
        "--data-overrides-json",
        default=None,
        help="JSON object merged into the checkpoint's data config (pins the eval distribution).",
    )
    args = parser.parse_args()

    data_overrides: dict[str, Any] = {}
    if args.data_overrides_json is not None:
        data_overrides.update(json.loads(args.data_overrides_json))
    if args.snr_db_min is not None:
        data_overrides["snr_db_min"] = args.snr_db_min
    if args.snr_db_max is not None:
        data_overrides["snr_db_max"] = args.snr_db_max
    if args.noise_types_json is not None:
        data_overrides["noise_types"] = parse_noise_types(args.noise_types_json)

    result = evaluate_checkpoint(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        device_name=args.device,
        scenarios=args.scenarios,
        active_components=args.active_components,
        batches=args.batches,
        batch_size=args.batch_size,
        data_overrides=data_overrides,
        evaluation_seed=args.evaluation_seed,
        middle_checkpoint=args.middle_checkpoint,
        endpoint_confidence_threshold=args.endpoint_confidence_threshold,
        middle_min_primary_confidence=args.middle_min_primary_confidence,
        primary_temperature=args.primary_temperature,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
