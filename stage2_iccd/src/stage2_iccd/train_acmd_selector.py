from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from ifnet_stage1.config import choose_device


LABELS = ("initial", "physics_acmd", "gated_acmd")
FEATURE_COLUMNS = (
    "initial_min_gap_hz",
    "initial_mean_gap_hz",
    "jump_valid_count",
    "physics_gate_mean",
    "physics_applied_delta_rms_hz",
    "physics_residual_rms_hz",
    "physics_direction_penalty_hz",
    "physics_direction_flip_rate",
    "physics_small_gap_gate",
    "physics_jump_gate",
    "physics_refined_min_gap_hz",
    "physics_refined_mean_gap_hz",
    "gated_gate_mean",
    "gated_applied_delta_rms_hz",
    "gated_residual_rms_hz",
    "gated_direction_penalty_hz",
    "gated_direction_flip_rate",
    "gated_small_gap_gate",
    "gated_jump_gate",
    "gated_refined_min_gap_hz",
    "gated_refined_mean_gap_hz",
)


class ACMDSelector(nn.Module):
    def __init__(self, in_features: int, hidden: int = 48, num_classes: int = len(LABELS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_all_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(load_rows(path))
    return rows


def candidate_matrix(rows: list[dict[str, Any]], suffix: str) -> torch.Tensor:
    return torch.tensor(
        [
            [
                float(row[f"initial_{suffix}"]),
                float(row[f"physics_acmd_{suffix}"]),
                float(row[f"gated_acmd_{suffix}"]),
            ]
            for row in rows
        ],
        dtype=torch.float32,
    )


def target_label(row: dict[str, Any], target: str) -> str:
    if target == "safety":
        return str(row.get("oracle_best_safety", row["oracle_best"]))
    return str(row.get("oracle_best_mae", row["oracle_best"]))


def rows_to_tensors(rows: list[dict[str, Any]], target: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.tensor([[float(row[col]) for col in FEATURE_COLUMNS] for row in rows], dtype=torch.float32)
    y = torch.tensor([LABELS.index(target_label(row, target)) for row in rows], dtype=torch.long)
    maes = candidate_matrix(rows, "mae_hz")
    if target == "safety" and "initial_safety_score_hz" in rows[0]:
        costs = candidate_matrix(rows, "safety_score_hz")
    else:
        costs = maes
    return x, y, maes, costs


def split_indices(n_items: int, val_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    indices = list(range(n_items))
    rng = random.Random(seed)
    rng.shuffle(indices)
    val_count = max(1, int(round(n_items * val_fraction)))
    val = torch.tensor(indices[:val_count], dtype=torch.long)
    train = torch.tensor(indices[val_count:], dtype=torch.long)
    return train, val


def standardize(train_x: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0).clamp_min(1.0e-6)
    return (x - mean) / std, mean, std


def evaluate(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    maes: torch.Tensor,
    costs: torch.Tensor,
    guarded_threshold: float = 0.95,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=1)
        probs = torch.softmax(logits, dim=1)
        conf = probs.amax(dim=1)
        oracle_mae = maes.amin(dim=1)
        selected_mae = maes.gather(1, pred.view(-1, 1)).squeeze(1)
        guarded_pred = torch.full_like(pred, LABELS.index("gated_acmd"))
        guarded_switch = (pred != LABELS.index("gated_acmd")) & (conf >= float(guarded_threshold))
        guarded_pred[guarded_switch] = pred[guarded_switch]
        guarded_mae = maes.gather(1, guarded_pred.view(-1, 1)).squeeze(1)
        expected_mae = (probs * maes).sum(dim=1)
        gated_mae = maes[:, LABELS.index("gated_acmd")]
        physics_mae = maes[:, LABELS.index("physics_acmd")]
        initial_mae = maes[:, LABELS.index("initial")]
        oracle_cost = costs.amin(dim=1)
        selected_cost = costs.gather(1, pred.view(-1, 1)).squeeze(1)
        guarded_cost = costs.gather(1, guarded_pred.view(-1, 1)).squeeze(1)
        expected_cost = (probs * costs).sum(dim=1)
        gated_cost = costs[:, LABELS.index("gated_acmd")]
    return {
        "accuracy": float((pred == y).float().mean().cpu()),
        "selected_mae_hz": float(selected_mae.mean().cpu()),
        "guarded_mae_hz": float(guarded_mae.mean().cpu()),
        "expected_mae_hz": float(expected_mae.mean().cpu()),
        "oracle_mae_hz": float(oracle_mae.mean().cpu()),
        "selected_regret_hz": float((selected_mae - oracle_mae).mean().cpu()),
        "guarded_regret_hz": float((guarded_mae - oracle_mae).mean().cpu()),
        "expected_regret_hz": float((expected_mae - oracle_mae).mean().cpu()),
        "guarded_switch_count": int(guarded_switch.sum().cpu()),
        "initial_mae_hz": float(initial_mae.mean().cpu()),
        "physics_acmd_mae_hz": float(physics_mae.mean().cpu()),
        "gated_acmd_mae_hz": float(gated_mae.mean().cpu()),
        "selected_cost_hz": float(selected_cost.mean().cpu()),
        "guarded_cost_hz": float(guarded_cost.mean().cpu()),
        "expected_cost_hz": float(expected_cost.mean().cpu()),
        "oracle_cost_hz": float(oracle_cost.mean().cpu()),
        "selected_cost_regret_hz": float((selected_cost - oracle_cost).mean().cpu()),
        "guarded_cost_regret_hz": float((guarded_cost - oracle_cost).mean().cpu()),
        "expected_cost_regret_hz": float((expected_cost - oracle_cost).mean().cpu()),
        "gated_cost_hz": float(gated_cost.mean().cpu()),
    }


def selector_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    costs: torch.Tensor,
    criterion: nn.Module,
    args: argparse.Namespace,
) -> torch.Tensor:
    ce_loss = criterion(logits, labels)
    temperature = max(float(args.regret_temperature), 1.0e-3)
    probs = torch.softmax(logits / temperature, dim=1)
    expected_cost = (probs * costs).sum(dim=1)
    oracle_cost = costs.amin(dim=1)
    regret_loss = (expected_cost - oracle_cost).mean()
    if args.objective == "ce":
        return ce_loss
    if args.objective == "regret":
        return float(args.regret_weight) * regret_loss
    return float(args.ce_weight) * ce_loss + float(args.regret_weight) * regret_loss


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = choose_device(str(args.device))
    rows = load_all_rows([Path(path) for path in args.csv])
    x, y, maes, costs = rows_to_tensors(rows, str(args.target))
    train_idx, val_idx = split_indices(len(rows), float(args.val_fraction), int(args.seed))
    x_norm, mean, std = standardize(x.index_select(0, train_idx), x)
    x_norm = x_norm.to(device)
    y = y.to(device)
    maes = maes.to(device)
    costs = costs.to(device)
    train_idx = train_idx.to(device)
    val_idx = val_idx.to(device)

    model = ACMDSelector(x.shape[1], hidden=int(args.hidden)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    if bool(args.class_balanced):
        class_counts = torch.bincount(y.index_select(0, train_idx), minlength=len(LABELS)).to(dtype=torch.float32)
        class_weights = class_counts.sum() / class_counts.clamp_min(1.0)
        class_weights = class_weights / class_weights.mean().clamp_min(1.0e-6)
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    history = []
    for step in range(1, int(args.steps) + 1):
        model.train()
        choice = train_idx[torch.randint(train_idx.numel(), (min(int(args.batch_size), train_idx.numel()),), device=device)]
        batch_x = x_norm.index_select(0, choice)
        batch_y = y.index_select(0, choice)
        batch_costs = costs.index_select(0, choice)
        logits = model(batch_x)
        loss = selector_loss(logits, batch_y, batch_costs, criterion, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % int(args.print_every) == 0 or step == int(args.steps):
            train_metrics = evaluate(
                model,
                x_norm.index_select(0, train_idx),
                y.index_select(0, train_idx),
                maes.index_select(0, train_idx),
                costs.index_select(0, train_idx),
                guarded_threshold=float(args.guarded_threshold),
            )
            val_metrics = evaluate(
                model,
                x_norm.index_select(0, val_idx),
                y.index_select(0, val_idx),
                maes.index_select(0, val_idx),
                costs.index_select(0, val_idx),
                guarded_threshold=float(args.guarded_threshold),
            )
            row = {"step": step, "loss": float(loss.detach().cpu()), "train": train_metrics, "val": val_metrics}
            history.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "feature_columns": FEATURE_COLUMNS,
        "labels": LABELS,
        "mean": mean.cpu(),
        "std": std.cpu(),
        "config": vars(args),
    }
    torch.save(payload, out_dir / "selector.pt")
    final = history[-1] if history else {
        "train": evaluate(
            model,
            x_norm.index_select(0, train_idx),
            y.index_select(0, train_idx),
            maes.index_select(0, train_idx),
            costs.index_select(0, train_idx),
            guarded_threshold=float(args.guarded_threshold),
        ),
        "val": evaluate(
            model,
            x_norm.index_select(0, val_idx),
            y.index_select(0, val_idx),
            maes.index_select(0, val_idx),
            costs.index_select(0, val_idx),
            guarded_threshold=float(args.guarded_threshold),
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps({"history": history, "final": final}, indent=2), encoding="utf-8")
    return {"out_dir": str(out_dir), "final": final}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", default=["stage2_iccd/runs/acmd_candidate_oracle_p35_v1/acmd_candidate_oracle.csv"])
    parser.add_argument("--out-dir", default="stage2_iccd/runs/acmd_selector_p35_v1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--class-balanced", action="store_true")
    parser.add_argument("--target", choices=["mae", "safety"], default="mae")
    parser.add_argument("--objective", choices=["ce", "regret", "hybrid"], default="hybrid")
    parser.add_argument("--regret-temperature", type=float, default=0.75)
    parser.add_argument("--ce-weight", type=float, default=0.25)
    parser.add_argument("--regret-weight", type=float, default=1.0)
    parser.add_argument("--guarded-threshold", type=float, default=0.95)
    args = parser.parse_args()
    print(json.dumps(train(args), indent=2))


if __name__ == "__main__":
    main()
