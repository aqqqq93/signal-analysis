from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from ifnet_stage1.config import choose_device
from ifnet_stage1.simulation import SCENARIOS, ChirpSimulator

from .acmd_unrolled import component_gap
from .train_acmd_unrolled import (
    delta_direction_penalty,
    jump_gate_penalty,
    make_jump_band_mask,
    make_initial_if,
    make_model,
    make_sim_config,
    make_update_mask,
    small_gap_gate_penalty,
)


def load_args_from_checkpoint(path: Path) -> argparse.Namespace:
    checkpoint = torch.load(path, map_location="cpu")
    config = dict(checkpoint.get("config", {}))
    if not config:
        raise ValueError(f"Checkpoint has no config payload: {path}")
    return argparse.Namespace(**config)


def load_gated_model(path: Path, args: argparse.Namespace, sim_cfg, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu")
    model = make_model(args, sim_cfg, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def parse_json_object(text: str | None, name: str) -> dict[str, Any] | None:
    if not text:
        return None
    if text.startswith("@"):
        text = Path(text[1:]).read_text(encoding="utf-8")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must decode to a JSON object.")
    return payload


def sample_active_perm_l1(pred: torch.Tensor, target: torch.Tensor, active_mask: torch.Tensor | None) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"Expected matching IF shapes, got {tuple(pred.shape)} and {tuple(target.shape)}")
    bsz, num_components, _ = pred.shape
    if active_mask is None:
        active_mask = torch.ones((bsz, num_components), device=pred.device, dtype=pred.dtype)
    else:
        active_mask = active_mask.to(device=pred.device, dtype=pred.dtype)
    costs = []
    for perm in itertools.permutations(range(num_components)):
        perm_idx = torch.tensor(perm, device=pred.device)
        target_perm = target.index_select(1, perm_idx)
        mask_perm = active_mask.index_select(1, perm_idx)
        per_component = (pred - target_perm).abs().mean(dim=-1)
        costs.append((per_component * mask_perm).sum(dim=1) / mask_perm.sum(dim=1).clamp_min(1.0))
    return torch.stack(costs, dim=0).amin(dim=0)


def sample_active_direct_l1(pred: torch.Tensor, target: torch.Tensor, active_mask: torch.Tensor | None) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"Expected matching IF shapes, got {tuple(pred.shape)} and {tuple(target.shape)}")
    bsz, num_components, _ = pred.shape
    if active_mask is None:
        active_mask = torch.ones((bsz, num_components), device=pred.device, dtype=pred.dtype)
    else:
        active_mask = active_mask.to(device=pred.device, dtype=pred.dtype)
    per_component = (pred - target).abs().mean(dim=-1)
    return (per_component * active_mask).sum(dim=1) / active_mask.sum(dim=1).clamp_min(1.0)


def sample_identity_excess(
    pred: torch.Tensor,
    target: torch.Tensor,
    active_mask: torch.Tensor | None,
    perm_mae: torch.Tensor,
) -> torch.Tensor:
    direct_mae = sample_active_direct_l1(pred, target, active_mask)
    return (direct_mae - perm_mae).clamp_min(0.0)


def sample_jump_band_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    batch: dict[str, torch.Tensor],
    sim_cfg,
    active_mask: torch.Tensor | None,
    radius_samples: int,
) -> torch.Tensor:
    band_mask = make_jump_band_mask(batch, sim_cfg, radius_samples=max(1, int(radius_samples)))
    if band_mask is None:
        return torch.zeros(pred.shape[0], device=pred.device, dtype=pred.dtype)
    weight = band_mask.to(device=pred.device, dtype=pred.dtype)
    if active_mask is not None:
        weight = weight * active_mask.to(device=pred.device, dtype=pred.dtype).unsqueeze(-1)
    abs_err = (pred - target).abs()
    denom = weight.sum(dim=(1, 2)).clamp_min(1.0)
    return (abs_err * weight).sum(dim=(1, 2)) / denom


def sample_small_gap_identity_risk(
    pred: torch.Tensor,
    target: torch.Tensor,
    active_mask: torch.Tensor | None,
    perm_mae: torch.Tensor,
    initial_gap: torch.Tensor,
    gap_hz: float,
) -> torch.Tensor:
    if pred.shape[1] <= 1 or gap_hz <= 0.0:
        return torch.zeros(pred.shape[0], device=pred.device, dtype=pred.dtype)
    identity = sample_identity_excess(pred, target, active_mask, perm_mae)
    gap_weight = (1.0 - initial_gap.amin(dim=(1, 2)) / float(gap_hz)).clamp(0.0, 1.0)
    return identity * gap_weight


def acmd_history_features(out: dict[str, Any], update_mask: torch.Tensor | None, small_gap_hz: float) -> dict[str, torch.Tensor]:
    history = out["acmd_history"]
    gate = torch.stack([item["gate"].mean(dim=(1, 2)) for item in history], dim=0).mean(dim=0)
    applied = torch.stack([item["delta_applied_hz"].pow(2).mean(dim=(1, 2)).sqrt() for item in history], dim=0).mean(dim=0)
    residual = torch.stack([item["residual_hz"].pow(2).mean(dim=(1, 2)).sqrt() for item in history], dim=0).mean(dim=0)
    direction_penalty, flip_rate = per_sample_delta_direction(history)
    gap = component_gap(out["refined_if_hz"])
    return {
        "gate_mean": gate,
        "applied_delta_rms_hz": applied,
        "residual_rms_hz": residual,
        "direction_penalty_hz": direction_penalty,
        "direction_flip_rate": flip_rate,
        "small_gap_gate": per_sample_small_gap_gate(history, small_gap_hz),
        "jump_gate": per_sample_jump_gate(history, update_mask),
        "refined_min_gap_hz": gap.amin(dim=(1, 2)),
        "refined_mean_gap_hz": gap.mean(dim=(1, 2)),
    }


def per_sample_delta_direction(history: list[dict[str, torch.Tensor]], min_delta_hz: float = 0.25) -> tuple[torch.Tensor, torch.Tensor]:
    if len(history) < 2:
        zeros = torch.zeros(history[0]["delta_applied_hz"].shape[0], device=history[0]["delta_applied_hz"].device)
        return zeros, zeros
    penalties = []
    flips = []
    for prev, cur in zip(history[:-1], history[1:], strict=False):
        prev_delta = prev["delta_applied_hz"]
        cur_delta = cur["delta_applied_hz"]
        product = prev_delta * cur_delta
        active = (prev_delta.abs() > min_delta_hz) & (cur_delta.abs() > min_delta_hz)
        scale = (prev_delta.abs() + cur_delta.abs()).detach().clamp_min(1.0)
        penalties.append((torch.relu(-product) / scale).masked_fill(~active, 0.0).mean(dim=(1, 2)))
        flips.append((active & (product < 0.0)).to(dtype=prev_delta.dtype).mean(dim=(1, 2)))
    return torch.stack(penalties, dim=0).mean(dim=0), torch.stack(flips, dim=0).mean(dim=0)


def per_sample_small_gap_gate(history: list[dict[str, torch.Tensor]], gap_hz: float) -> torch.Tensor:
    values = []
    for item in history:
        gap = component_gap(item["if_hz"])
        weight = (1.0 - gap / float(gap_hz)).clamp(0.0, 1.0).detach()
        values.append((weight * item["gate"]).mean(dim=(1, 2)))
    return torch.stack(values, dim=0).mean(dim=0)


def per_sample_jump_gate(history: list[dict[str, torch.Tensor]], update_mask: torch.Tensor | None) -> torch.Tensor:
    gate = history[0]["gate"]
    if update_mask is None:
        return torch.zeros(gate.shape[0], device=gate.device, dtype=gate.dtype)
    jump_weight = (1.0 - update_mask.to(device=gate.device, dtype=gate.dtype)).detach()
    denom = jump_weight.sum(dim=(1, 2)).clamp_min(1.0)
    values = [(jump_weight * item["gate"]).sum(dim=(1, 2)) / denom for item in history]
    return torch.stack(values, dim=0).mean(dim=0)


@torch.no_grad()
def export(args: argparse.Namespace) -> dict[str, Any]:
    device = choose_device(str(args.device))
    checkpoint_path = Path(args.gated_checkpoint)
    model_args = load_args_from_checkpoint(checkpoint_path)
    model_args.eval_scenarios = list(args.scenarios)
    model_args.n_samples = int(args.n_samples or model_args.n_samples)
    model_args.eval_batch_size = int(args.batch_size)
    model_args.init_noise_hz = float(args.init_noise_hz if args.init_noise_hz is not None else model_args.init_noise_hz)
    model_args.init_smooth_kernel = int(args.init_smooth_kernel if args.init_smooth_kernel is not None else model_args.init_smooth_kernel)
    model_args.jump_mask_radius_samples = int(args.jump_mask_radius_samples)
    model_args.small_gap_gate_hz = float(args.small_gap_gate_hz)
    if args.snr_db_min is not None:
        model_args.snr_db_min = float(args.snr_db_min)
    if args.snr_db_max is not None:
        model_args.snr_db_max = float(args.snr_db_max)
    noise_types = parse_json_object(args.noise_types_json, "noise_types_json")
    scenario_params = parse_json_object(args.scenario_params_json, "scenario_params_json")
    if noise_types is not None:
        model_args.noise_types = noise_types
    if scenario_params is not None:
        model_args.scenario_params = scenario_params

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for scenario_idx, scenario in enumerate(args.scenarios):
        sim_cfg = make_sim_config(model_args, [scenario])
        simulator = ChirpSimulator(sim_cfg, seed=int(args.seed) + scenario_idx * 1000)
        gated = load_gated_model(checkpoint_path, model_args, sim_cfg, device)
        physics_args = argparse.Namespace(**vars(model_args))
        physics_args.correction_mode = "physics"
        physics = make_model(physics_args, sim_cfg, device)
        physics.eval()

        target_samples = int(args.samples_per_scenario)
        is_hard_scenario = bool(args.mine_hard) and scenario in set(args.hard_scenarios)
        draw_budget = target_samples * int(args.max_draws_multiplier) if is_hard_scenario else target_samples
        scenario_rows: list[dict[str, Any]] = []
        drawn = 0
        pbar = tqdm(total=draw_budget, desc=f"export-{scenario}")
        while drawn < draw_budget:
            batch_size = min(int(args.batch_size), draw_budget - drawn)
            batch = simulator.generate_batch(batch_size, device=device)
            initial_if = make_initial_if(batch, sim_cfg, float(model_args.init_noise_hz), int(model_args.init_smooth_kernel)).detach()
            update_mask = make_update_mask(batch, sim_cfg, int(model_args.jump_mask_radius_samples))
            initial_out = gated.iccd(batch["signal"], initial_if)
            physics_out = physics(batch["signal"], initial_if, update_mask=update_mask)
            gated_out = gated(batch["signal"], initial_if, update_mask=update_mask)

            candidate_ifs = {
                "initial": initial_if,
                "physics_acmd": physics_out["refined_if_hz"],
                "gated_acmd": gated_out["refined_if_hz"],
            }
            maes = {
                name: sample_active_perm_l1(candidate, batch["if_hz"], batch.get("active_mask"))
                for name, candidate in candidate_ifs.items()
            }
            direct_maes = {
                name: sample_active_direct_l1(candidate, batch["if_hz"], batch.get("active_mask"))
                for name, candidate in candidate_ifs.items()
            }
            identity_excess = {
                name: (direct_maes[name] - maes[name]).clamp_min(0.0)
                for name in candidate_ifs
            }
            jump_band_maes = {
                name: sample_jump_band_l1(
                    candidate,
                    batch["if_hz"],
                    batch,
                    sim_cfg,
                    batch.get("active_mask"),
                    radius_samples=int(args.safety_jump_radius_samples),
                )
                for name, candidate in candidate_ifs.items()
            }
            stacked = torch.stack([maes["initial"], maes["physics_acmd"], maes["gated_acmd"]], dim=1)
            labels = ["initial", "physics_acmd", "gated_acmd"]
            initial_gap = component_gap(initial_if)
            small_gap_identity = {
                name: sample_small_gap_identity_risk(
                    candidate,
                    batch["if_hz"],
                    batch.get("active_mask"),
                    maes[name],
                    initial_gap,
                    gap_hz=float(args.safety_small_gap_hz),
                )
                for name, candidate in candidate_ifs.items()
            }
            safety_scores = {
                name: (
                    maes[name]
                    + float(args.safety_identity_weight) * identity_excess[name]
                    + float(args.safety_jump_weight) * jump_band_maes[name]
                    + float(args.safety_small_gap_identity_weight) * small_gap_identity[name]
                )
                for name in candidate_ifs
            }
            safety_stacked = torch.stack(
                [safety_scores["initial"], safety_scores["physics_acmd"], safety_scores["gated_acmd"]],
                dim=1,
            )
            best_idx = stacked.argmin(dim=1)
            safety_best_idx = safety_stacked.argmin(dim=1)
            chosen_best_idx = safety_best_idx if str(args.oracle_target) == "safety" else best_idx
            physics_features = acmd_history_features(physics_out, update_mask, float(model_args.small_gap_gate_hz))
            gated_features = acmd_history_features(gated_out, update_mask, float(model_args.small_gap_gate_hz))
            for idx in range(batch_size):
                sample_maes = stacked[idx]
                oracle_mae = sample_maes.amin()
                sorted_maes = sample_maes.sort().values
                sample_scores = safety_stacked[idx]
                oracle_safety = sample_scores.amin()
                sorted_scores = sample_scores.sort().values
                row = {
                    "scenario": scenario,
                    "oracle_best": labels[int(chosen_best_idx[idx].cpu())],
                    "oracle_best_mae": labels[int(best_idx[idx].cpu())],
                    "oracle_best_safety": labels[int(safety_best_idx[idx].cpu())],
                    "initial_mae_hz": float(maes["initial"][idx].cpu()),
                    "physics_acmd_mae_hz": float(maes["physics_acmd"][idx].cpu()),
                    "gated_acmd_mae_hz": float(maes["gated_acmd"][idx].cpu()),
                    "initial_direct_mae_hz": float(direct_maes["initial"][idx].cpu()),
                    "physics_acmd_direct_mae_hz": float(direct_maes["physics_acmd"][idx].cpu()),
                    "gated_acmd_direct_mae_hz": float(direct_maes["gated_acmd"][idx].cpu()),
                    "initial_identity_excess_hz": float(identity_excess["initial"][idx].cpu()),
                    "physics_acmd_identity_excess_hz": float(identity_excess["physics_acmd"][idx].cpu()),
                    "gated_acmd_identity_excess_hz": float(identity_excess["gated_acmd"][idx].cpu()),
                    "initial_jump_band_mae_hz": float(jump_band_maes["initial"][idx].cpu()),
                    "physics_acmd_jump_band_mae_hz": float(jump_band_maes["physics_acmd"][idx].cpu()),
                    "gated_acmd_jump_band_mae_hz": float(jump_band_maes["gated_acmd"][idx].cpu()),
                    "initial_safety_score_hz": float(safety_scores["initial"][idx].cpu()),
                    "physics_acmd_safety_score_hz": float(safety_scores["physics_acmd"][idx].cpu()),
                    "gated_acmd_safety_score_hz": float(safety_scores["gated_acmd"][idx].cpu()),
                    "oracle_mae_hz": float(oracle_mae.cpu()),
                    "oracle_margin_hz": float((sorted_maes[1] - sorted_maes[0]).cpu()),
                    "gated_regret_hz": float((maes["gated_acmd"][idx] - oracle_mae).cpu()),
                    "oracle_safety_score_hz": float(oracle_safety.cpu()),
                    "oracle_safety_margin_hz": float((sorted_scores[1] - sorted_scores[0]).cpu()),
                    "gated_safety_regret_hz": float((safety_scores["gated_acmd"][idx] - oracle_safety).cpu()),
                    "initial_min_gap_hz": float(initial_gap[idx].amin().cpu()),
                    "initial_mean_gap_hz": float(initial_gap[idx].mean().cpu()),
                    "jump_valid_count": int(batch["jump_valid"][idx].to(dtype=torch.int64).sum().cpu()),
                }
                for prefix, features in (("physics", physics_features), ("gated", gated_features)):
                    for key, value in features.items():
                        row[f"{prefix}_{key}"] = float(value[idx].cpu())
                scenario_rows.append(row)
            drawn += batch_size
            pbar.update(batch_size)
        pbar.close()
        selected_rows = select_hard_rows(
            scenario_rows,
            target_samples=target_samples,
            hard=is_hard_scenario,
            min_failure_fraction=float(args.min_failure_fraction),
            tie_margin_hz=float(args.tie_margin_hz),
        )
        for row in selected_rows:
            row["sample_index"] = len(rows)
            rows.append(row)

    csv_path = out_dir / "acmd_candidate_oracle.csv"
    json_path = out_dir / "acmd_candidate_oracle.json"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    json_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    return {"csv": str(csv_path), "json": str(json_path), "summary": summary}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scenario.setdefault(str(row["scenario"]), []).append(row)
    summary: dict[str, Any] = {}
    for scenario, items in by_scenario.items():
        counts: dict[str, int] = {}
        for item in items:
            counts[str(item["oracle_best"])] = counts.get(str(item["oracle_best"]), 0) + 1
        safety_counts: dict[str, int] = {}
        for item in items:
            safety_counts[str(item.get("oracle_best_safety", item["oracle_best"]))] = (
                safety_counts.get(str(item.get("oracle_best_safety", item["oracle_best"])), 0) + 1
            )
        summary[scenario] = {
            "count": len(items),
            "oracle_counts": counts,
            "safety_oracle_counts": safety_counts,
            "initial_mae_hz": mean(items, "initial_mae_hz"),
            "physics_acmd_mae_hz": mean(items, "physics_acmd_mae_hz"),
            "gated_acmd_mae_hz": mean(items, "gated_acmd_mae_hz"),
            "initial_safety_score_hz": mean(items, "initial_safety_score_hz"),
            "physics_acmd_safety_score_hz": mean(items, "physics_acmd_safety_score_hz"),
            "gated_acmd_safety_score_hz": mean(items, "gated_acmd_safety_score_hz"),
            "gated_gate_mean": mean(items, "gated_gate_mean"),
            "gated_direction_flip_rate": mean(items, "gated_direction_flip_rate"),
        }
    return summary


def select_hard_rows(
    rows: list[dict[str, Any]],
    target_samples: int,
    hard: bool,
    min_failure_fraction: float,
    tie_margin_hz: float,
) -> list[dict[str, Any]]:
    if not hard or len(rows) <= target_samples:
        return rows[:target_samples]
    failures = [row for row in rows if str(row["oracle_best"]) != "gated_acmd"]
    ties = [
        row
        for row in rows
        if str(row["oracle_best"]) == "gated_acmd" and float(row["oracle_margin_hz"]) <= float(tie_margin_hz)
    ]
    easy = [
        row
        for row in rows
        if str(row["oracle_best"]) == "gated_acmd" and float(row["oracle_margin_hz"]) > float(tie_margin_hz)
    ]
    failures.sort(key=lambda row: float(row["gated_regret_hz"]), reverse=True)
    ties.sort(key=lambda row: float(row["oracle_margin_hz"]))
    easy.sort(key=lambda row: float(row["oracle_margin_hz"]))
    desired_failures = min(len(failures), int(round(target_samples * min_failure_fraction)))
    selected = failures[:desired_failures]
    selected_ids = {id(row) for row in selected}
    for source in (failures[desired_failures:], ties, easy):
        for row in source:
            if id(row) in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(id(row))
            if len(selected) >= target_samples:
                return selected
    return selected[:target_samples]


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(sum(float(row[key]) for row in rows) / max(len(rows), 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gated-checkpoint", default="stage2_iccd/runs/acmd_unrolled_p35_balanced_v1/latest.pt")
    parser.add_argument("--out-dir", default="stage2_iccd/runs/acmd_candidate_oracle_p35")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--samples-per-scenario", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-samples", type=int, default=0)
    parser.add_argument("--init-noise-hz", type=float, default=None)
    parser.add_argument("--init-smooth-kernel", type=int, default=None)
    parser.add_argument("--snr-db-min", type=float, default=None)
    parser.add_argument("--snr-db-max", type=float, default=None)
    parser.add_argument("--noise-types-json", default=None)
    parser.add_argument("--scenario-params-json", default=None)
    parser.add_argument("--jump-mask-radius-samples", type=int, default=8)
    parser.add_argument("--small-gap-gate-hz", type=float, default=28.0)
    parser.add_argument("--mine-hard", action="store_true")
    parser.add_argument("--hard-scenarios", nargs="+", default=["near_parallel", "crossing", "local_jump"])
    parser.add_argument("--max-draws-multiplier", type=int, default=8)
    parser.add_argument("--min-failure-fraction", type=float, default=0.35)
    parser.add_argument("--tie-margin-hz", type=float, default=0.08)
    parser.add_argument("--oracle-target", choices=["mae", "safety"], default="mae")
    parser.add_argument("--safety-identity-weight", type=float, default=0.75)
    parser.add_argument("--safety-jump-weight", type=float, default=0.25)
    parser.add_argument("--safety-small-gap-identity-weight", type=float, default=0.75)
    parser.add_argument("--safety-small-gap-hz", type=float, default=32.0)
    parser.add_argument("--safety-jump-radius-samples", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(export(args), indent=2))


if __name__ == "__main__":
    main()
