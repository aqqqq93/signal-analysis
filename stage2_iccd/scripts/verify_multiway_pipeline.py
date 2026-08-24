"""Verify pipeline-level three-way selector reproduces the offline NPZ evaluation.

Three-way analogue of verify_takeover_pipeline.py: regenerates the export cells
for a given evaluation seed (same per-cell seed formula as export_takeover_data
/ eval_active_count), routes every batch through P15Stage2Pipeline with the
three-way selector enabled, and checks:
  1. regenerated labels/kinds match the reference NPZ pair (identical cells);
  2. per-sample model choice, chosen-score and final class indices match the
     offline selector application on the NPZ pair;
  3. aggregate metrics match the offline evaluation.

Usage (from repo root, PYTHONPATH=stage2_iccd/src;ifnet_stage1/src):
  python stage2_iccd/scripts/verify_multiway_pipeline.py \
      --checkpoint stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt \
      --middle-checkpoint stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt \
      --middle-b-checkpoint stage2_iccd/runs/active_count_1to6_middle_v8_4scale/latest.pt \
      --selector stage2_iccd/runs/takeover/selector3_v3v4v8_mlp.pt \
      --npz-a stage2_iccd/runs/takeover/export_frozen_v3v4.npz \
      --npz-b stage2_iccd/runs/takeover/export_frozen_v3v8.npz \
      --evaluation-seed 20260817 --margin 0.2 --endpoint-margin 0.2
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

from ifnet_stage1.config import choose_device
from ifnet_stage1.simulation import SCENARIOS, ChirpSimulator, sim_config_from_dict

from stage2_iccd.active_count import (
    active_count_config_from_dict,
    active_count_labels,
    active_count_names,
)
from stage2_iccd.pipeline import P15PipelineConfig, P15Stage2Pipeline
from stage2_iccd.train_active_count import inject_ood_samples, set_seed
from stage2_iccd.train_multiway_selector import load_multiway, predict_model_choice
from stage2_iccd.train_takeover_selector import _metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--middle-checkpoints", nargs="+", required=True,
                        help="middle checkpoints in selector member order (A=v4, B=v5, C=v8 for the 4-way stack)")
    parser.add_argument("--selector", required=True)
    parser.add_argument("--npz", nargs="+", required=True,
                        help="export NPZs, one per ensemble pair, in the same member order")
    parser.add_argument("--evaluation-seed", type=int, required=True)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--endpoint-margin", type=float, default=None)
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--active-components", nargs="*", type=int, default=None)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--data-overrides-json", default=None)
    parser.add_argument("--three-checkpoint", default="stage2_iccd/runs/three_component_stft_candidate_p25/latest.pt")
    parser.add_argument("--variable-checkpoint", default="stage2_iccd/runs/gear_variable_1to6_p1/latest.pt")
    parser.add_argument("--crossing-checkpoint", default="stage2_iccd/runs/crossing_first_candidate_p25/latest.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    overrides = json.loads(args.data_overrides_json) if args.data_overrides_json else None

    data = load_multiway(args.npz)
    if len(args.middle_checkpoints) != len(data["probs_list"]) - 1:
        raise ValueError("middle-checkpoints count must equal ensemble members minus the primary.")
    bundle = torch.load(args.selector, map_location="cpu", weights_only=False)
    choice_off, scores_off = predict_model_choice(
        bundle, data["probs_list"], args.margin, args.endpoint_margin, tf_list=data.get("tf_list")
    )
    preds_per_model = np.stack([p.argmax(axis=1) for p in data["probs_list"]], axis=1)
    preds_off = preds_per_model[np.arange(choice_off.shape[0]), choice_off]
    chosen_score_off = scores_off[np.arange(choice_off.shape[0]), choice_off]

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model_cfg = active_count_config_from_dict(ckpt.get("model_cfg", cfg.get("active_count")))
    names = active_count_names(model_cfg.num_classes, include_reject_class=model_cfg.include_reject_class)
    base_seed = int(args.evaluation_seed)

    middles = list(args.middle_checkpoints) + [None] * (4 - len(args.middle_checkpoints))
    pipeline = P15Stage2Pipeline(
        P15PipelineConfig(
            active_checkpoint=args.checkpoint,
            middle_active_checkpoint=middles[0],
            middle_b_active_checkpoint=middles[1],
            middle_c_active_checkpoint=middles[2],
            middle_d_active_checkpoint=middles[3],
            takeover_selector_checkpoint=args.selector,
            takeover_threshold=float(args.margin),
            takeover_endpoint_threshold=args.endpoint_margin,
            three_checkpoint=args.three_checkpoint,
            variable_checkpoint=args.variable_checkpoint,
            crossing_checkpoint=args.crossing_checkpoint,
            use_scenario_hints=False,
        ),
        device=device,
    )
    # Seed after pipeline construction so the global RNG stream matches
    # export_takeover_data at the start of cell generation.
    set_seed(base_seed + 555)

    selected_scenarios = args.scenarios or ["linear", "quadratic", "cubic"]
    selected_active = args.active_components or [1, 2]

    labels_all: list[np.ndarray] = []
    kind_all: list[str] = []
    choice_pipe: list[np.ndarray] = []
    score_pipe: list[np.ndarray] = []
    preds_pipe: list[np.ndarray] = []

    def _run_batch(batch, kind):
        labels = active_count_labels(
            batch["active_mask"],
            num_classes=len(names),
            include_reject_class=model_cfg.include_reject_class,
        )
        route = pipeline.route(batch["signal"].to(device), sim_cfg.fs)
        labels_all.append(labels.cpu().numpy())
        kind_all.extend([kind] * len(labels))
        choice_pipe.append(route["multiway_choice"].detach().cpu().numpy())
        score_pipe.append(route["middle_takeover_prob"].detach().cpu().numpy())
        preds_pipe.append(route["active_class_index"].detach().cpu().numpy())

    n_rows = 0
    for active in selected_active:
        for scenario in selected_scenarios:
            sim_data = dict(cfg["data"])
            if overrides:
                sim_data.update(overrides)
            sim_data["active_components"] = int(active)
            configured = list(dict(sim_data.get("scenario_weights", {})).keys())
            scenario_names = tuple(dict.fromkeys([*SCENARIOS, *configured, scenario]))
            sim_data["scenario_weights"] = {name: (1.0 if name == scenario else 0.0) for name in scenario_names}
            sim_cfg = sim_config_from_dict(sim_data)
            simulator = ChirpSimulator(sim_cfg, seed=base_seed + 7000 + active * 97 + n_rows)
            n_rows += 1
            for _ in range(args.batches):
                batch = simulator.generate_batch(args.batch_size, device=device)
                _run_batch(batch, "in_domain")

    if model_cfg.include_reject_class:
        sim_data = dict(cfg["data"])
        if overrides:
            sim_data.update(overrides)
        sim_cfg = sim_config_from_dict(sim_data)
        simulator = ChirpSimulator(sim_cfg, seed=base_seed + 99001)
        for _ in range(args.batches):
            batch = simulator.generate_batch(args.batch_size, device=device)
            inject_ood_samples(batch, probability=1.0, simulator=simulator)
            _run_batch(batch, "ood")

    labels_regen = np.concatenate(labels_all, axis=0)
    kind_regen = np.asarray(kind_all)
    choice_pipe = np.concatenate(choice_pipe, axis=0)
    score_pipe = np.concatenate(score_pipe, axis=0)
    preds_pipe = np.concatenate(preds_pipe, axis=0)

    labels_match = bool(np.array_equal(labels_regen, data["labels"]))
    kinds_match = bool(np.array_equal(kind_regen.astype(str), data["kind"].astype(str)))
    choice_match = bool(np.array_equal(choice_pipe, choice_off))
    score_max_diff = float(np.max(np.abs(score_pipe - chosen_score_off))) if labels_match else float("nan")
    preds_match = bool(np.array_equal(preds_pipe, preds_off))

    metrics_pipe = _metrics(data["labels"], preds_pipe, data["kind"].astype(str))
    metrics_off = _metrics(data["labels"], preds_off, data["kind"].astype(str))
    metrics_match = all(
        abs(float(metrics_pipe[k]) - float(metrics_off[k])) < 1.0e-9 for k in sorted(metrics_off)
    )

    ok = labels_match and kinds_match and choice_match and preds_match and metrics_match
    report = {
        "ok": ok,
        "labels_match": labels_match,
        "kinds_match": kinds_match,
        "choice_match": choice_match,
        "preds_match": preds_match,
        "metrics_match": metrics_match,
        "chosen_score_max_abs_diff": score_max_diff,
        "samples": int(labels_regen.shape[0]),
        "metrics_pipeline": metrics_pipe,
        "metrics_offline": metrics_off,
    }
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
