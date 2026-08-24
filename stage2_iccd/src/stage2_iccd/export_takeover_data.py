"""Export per-sample softmax vectors of the primary/middle active-count models.

Used to train and evaluate a LEARNED takeover selector (replaces the rule gate).
Cell seed formula matches eval_active_count so frozen-seed exports are comparable
to the frozen blind protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ifnet_stage1.config import choose_device
from ifnet_stage1.simulation import SCENARIOS, ChirpSimulator, sim_config_from_dict
from ifnet_stage1.tf import feature_channels, log_spectrogram, stft_config_from_dict

from .active_count import (
    ActiveCountClassifier,
    active_count_config_from_dict,
    active_count_labels,
    active_count_names,
    compute_peak_count_features,
)
from .train_active_count import inject_ood_samples, set_seed


def _load_model(checkpoint: str | Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model_cfg = active_count_config_from_dict(ckpt.get("model_cfg", cfg.get("active_count")))
    names = active_count_names(
        model_cfg.num_classes,
        include_reject_class=model_cfg.include_reject_class,
    )
    stft_cfg = stft_config_from_dict(cfg["stft"])
    model = ActiveCountClassifier(feature_channels(stft_cfg), model_cfg, num_classes=len(names)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return ckpt, model_cfg, names, stft_cfg, model


@torch.no_grad()
def export_takeover_data(
    checkpoint: str | Path,
    middle_checkpoint: str | Path,
    output: str | Path,
    device_name: str = "auto",
    scenarios: list[str] | None = None,
    active_components: list[int] | None = None,
    batches: int = 8,
    batch_size: int = 10,
    data_overrides: dict[str, Any] | None = None,
    evaluation_seed: int | None = None,
) -> dict[str, Any]:
    device = choose_device(device_name)
    ckpt, model_cfg, names, stft_cfg, model = _load_model(checkpoint, device)
    middle_ckpt, _, _, middle_stft_cfg, middle_model = _load_model(middle_checkpoint, device)
    # Heterogeneous-scale pairs (e.g. v3 3-scale + v8 4-scale) need per-model features.
    middle_stft_differs = dict(middle_ckpt["config"].get("stft", {})) != dict(ckpt["config"].get("stft", {}))
    cfg = ckpt["config"]
    base_seed = int(cfg.get("seed", 0)) if evaluation_seed is None else int(evaluation_seed)
    set_seed(base_seed + 555)  # deterministic OOD injection, same as eval_active_count

    selected_scenarios = scenarios or ["linear", "quadratic", "cubic"]
    selected_active = active_components or [1, 2]

    probs_primary: list[np.ndarray] = []
    probs_middle: list[np.ndarray] = []
    tf_primary: list[np.ndarray] = []
    tf_middle: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    scenario_all: list[str] = []
    active_all: list[int] = []
    kind_all: list[str] = []

    def _run_batch(batch, sim_cfg, scenario, active, kind):
        feats, _ = log_spectrogram(batch["signal"], stft_cfg, sim_cfg.fs)
        if middle_stft_differs:
            middle_feats, _ = log_spectrogram(batch["signal"], middle_stft_cfg, sim_cfg.fs)
        else:
            middle_feats = feats
        labels = active_count_labels(
            batch["active_mask"],
            num_classes=len(names),
            include_reject_class=model_cfg.include_reject_class,
        )
        pp = torch.softmax(model(feats), dim=1).cpu().numpy()
        pm = torch.softmax(middle_model(middle_feats), dim=1).cpu().numpy()
        # Ridge-structure TF features per model's own STFT view (G5 selector enrichment).
        tf_primary.append(compute_peak_count_features(feats, 8).cpu().numpy())
        tf_middle.append(compute_peak_count_features(middle_feats, 8).cpu().numpy())
        probs_primary.append(pp)
        probs_middle.append(pm)
        labels_all.append(labels.cpu().numpy())
        scenario_all.extend([scenario] * len(labels))
        active_all.extend([int(active)] * len(labels))
        kind_all.extend([kind] * len(labels))

    n_rows = 0
    for active in selected_active:
        for scenario in selected_scenarios:
            sim_data = dict(cfg["data"])
            if data_overrides:
                sim_data.update(data_overrides)
            sim_data["active_components"] = int(active)
            configured = list(dict(sim_data.get("scenario_weights", {})).keys())
            scenario_names = tuple(dict.fromkeys([*SCENARIOS, *configured, scenario]))
            sim_data["scenario_weights"] = {name: (1.0 if name == scenario else 0.0) for name in scenario_names}
            sim_cfg = sim_config_from_dict(sim_data)
            # Same per-cell seed formula as eval_active_count (len(rows) -> n_rows).
            simulator = ChirpSimulator(sim_cfg, seed=base_seed + 7000 + active * 97 + n_rows)
            n_rows += 1
            for _ in range(batches):
                batch = simulator.generate_batch(batch_size, device=device)
                _run_batch(batch, sim_cfg, scenario, active, "in_domain")

    if model_cfg.include_reject_class:
        sim_data = dict(cfg["data"])
        if data_overrides:
            sim_data.update(data_overrides)
        sim_cfg = sim_config_from_dict(sim_data)
        simulator = ChirpSimulator(sim_cfg, seed=base_seed + 99001)
        for _ in range(batches):
            batch = simulator.generate_batch(batch_size, device=device)
            inject_ood_samples(batch, probability=1.0, simulator=simulator)
            _run_batch(batch, sim_cfg, "ood_reject", 0, "ood")

    payload = {
        "probs_primary": np.concatenate(probs_primary, axis=0).astype(np.float32),
        "probs_middle": np.concatenate(probs_middle, axis=0).astype(np.float32),
        "tf_primary": np.concatenate(tf_primary, axis=0).astype(np.float32),
        "tf_middle": np.concatenate(tf_middle, axis=0).astype(np.float32),
        "labels": np.concatenate(labels_all, axis=0).astype(np.int64),
        "scenario": np.asarray(scenario_all),
        "active_components": np.asarray(active_all, dtype=np.int64),
        "kind": np.asarray(kind_all),
    }
    meta = {
        "checkpoint": str(checkpoint),
        "middle_checkpoint": str(middle_checkpoint),
        "batches": int(batches),
        "batch_size": int(batch_size),
        "evaluation_seed": evaluation_seed,
        "data_overrides": data_overrides or {},
        "scenarios": selected_scenarios,
        "active": selected_active,
        "samples": int(payload["labels"].shape[0]),
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    (out.parent / f"{out.stem}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--middle-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--active-components", nargs="*", type=int, default=None)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--evaluation-seed", type=int, default=None)
    parser.add_argument("--data-overrides-json", default=None)
    args = parser.parse_args()
    overrides = json.loads(args.data_overrides_json) if args.data_overrides_json else None
    meta = export_takeover_data(
        checkpoint=args.checkpoint,
        middle_checkpoint=args.middle_checkpoint,
        output=args.output,
        device_name=args.device,
        scenarios=args.scenarios,
        active_components=args.active_components,
        batches=args.batches,
        batch_size=args.batch_size,
        data_overrides=overrides,
        evaluation_seed=args.evaluation_seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
