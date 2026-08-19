from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from ifnet_stage1.config import choose_device

from .train_acmd_selector import ACMDSelector, FEATURE_COLUMNS, evaluate, load_all_rows, rows_to_tensors


def select_indices(rows: list[dict[str, Any]], scenario: str | None, device: torch.device) -> torch.Tensor:
    if scenario is None:
        return torch.arange(len(rows), dtype=torch.long, device=device)
    indices = [idx for idx, row in enumerate(rows) if str(row["scenario"]) == scenario]
    return torch.tensor(indices, dtype=torch.long, device=device)


def evaluate_subset(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    maes: torch.Tensor,
    costs: torch.Tensor,
    indices: torch.Tensor,
    threshold: float,
) -> dict[str, float]:
    return evaluate(
        model,
        x.index_select(0, indices),
        y.index_select(0, indices),
        maes.index_select(0, indices),
        costs.index_select(0, indices),
        guarded_threshold=threshold,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    device = choose_device(str(args.device))
    checkpoint = torch.load(Path(args.selector), map_location=device)
    feature_columns = tuple(checkpoint.get("feature_columns", FEATURE_COLUMNS))
    if feature_columns != FEATURE_COLUMNS:
        raise ValueError(f"Feature columns mismatch: checkpoint={feature_columns}, current={FEATURE_COLUMNS}")
    model = ACMDSelector(len(FEATURE_COLUMNS), hidden=int(checkpoint["config"].get("hidden", 48))).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rows = load_all_rows([Path(path) for path in args.csv])
    x, y, maes, costs = rows_to_tensors(rows, str(args.target))
    mean = checkpoint["mean"].to(device=device, dtype=x.dtype)
    std = checkpoint["std"].to(device=device, dtype=x.dtype).clamp_min(1.0e-6)
    x = ((x.to(device) - mean) / std).to(device)
    y = y.to(device)
    maes = maes.to(device)
    costs = costs.to(device)

    scenarios = sorted({str(row["scenario"]) for row in rows})
    result: dict[str, Any] = {
        "selector": str(args.selector),
        "csv": [str(path) for path in args.csv],
        "target": str(args.target),
        "count": len(rows),
        "thresholds": {},
    }
    for threshold in args.thresholds:
        threshold_value = float(threshold)
        overall_idx = select_indices(rows, None, device)
        threshold_result: dict[str, Any] = {
            "overall": evaluate_subset(model, x, y, maes, costs, overall_idx, threshold_value),
            "by_scenario": {},
        }
        for scenario in scenarios:
            idx = select_indices(rows, scenario, device)
            if idx.numel() == 0:
                continue
            threshold_result["by_scenario"][scenario] = evaluate_subset(model, x, y, maes, costs, idx, threshold_value)
        result["thresholds"][str(threshold_value)] = threshold_result

    out_path = Path(args.out_json)
    if str(out_path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector", default="stage2_iccd/runs/acmd_selector_safety_mixed_v1/selector.pt")
    parser.add_argument("--csv", nargs="+", required=True)
    parser.add_argument("--target", choices=["mae", "safety"], default="safety")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.95, 0.8, 0.5])
    parser.add_argument("--out-json", default="stage2_iccd/runs/acmd_selector_safety_mixed_v1/eval.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
