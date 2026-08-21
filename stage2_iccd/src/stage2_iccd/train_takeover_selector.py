"""Learned takeover selector for the primary/middle active-count stack.

Trains a small MLP that predicts P(middle specialist is correct) from the two
models' softmax vectors, then applies the rule:
    prediction = middle if P(middle correct) > threshold else primary.
The threshold is picked on a separate validation seed; final numbers are only
reported on untouched seeds (frozen 20260817 / fresh 20260823).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def selector_features(probs_primary: np.ndarray, probs_middle: np.ndarray) -> np.ndarray:
    def _eng(probs: np.ndarray) -> np.ndarray:
        s = np.sort(probs, axis=1)
        conf = s[:, -1:]
        margin = s[:, -1:] - s[:, -2:-1]
        entropy = -(probs * np.log(probs + 1.0e-9)).sum(axis=1, keepdims=True)
        return np.concatenate([conf, margin, entropy], axis=1)

    pred_diff = (probs_primary.argmax(axis=1) != probs_middle.argmax(axis=1)).astype(np.float32)[:, None]
    return np.concatenate(
        [probs_primary, probs_middle, _eng(probs_primary), _eng(probs_middle), pred_diff],
        axis=1,
    ).astype(np.float32)


def _metrics(labels: np.ndarray, preds: np.ndarray, kinds: np.ndarray) -> dict[str, Any]:
    in_domain = kinds == "in_domain"
    ood = ~in_domain
    correct = labels == preds
    both = (labels > 0) & (preds > 0)
    within_one = correct | (both & (np.abs(labels - preds) <= 1))
    mid = in_domain & (labels >= 2) & (labels <= 5)
    out = {
        "overall_accuracy_indomain": float(correct[in_domain].mean()),
        "within_one_strict_indomain": float(within_one[in_domain].mean()),
        "k2_to_k5_accuracy": float(correct[mid].mean()) if mid.any() else float("nan"),
        "k1_accuracy": float(correct[in_domain & (labels == 1)].mean()),
        "k6_accuracy": float(correct[in_domain & (labels == 6)].mean()),
        "ood_reject_recall": float((preds[ood] == 0).mean()) if ood.any() else float("nan"),
    }
    return out


class TakeoverSelectorMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(48, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_selector(
    train_npz: str | Path,
    val_npz: str | Path,
    out_path: str | Path,
    epochs: int = 200,
    device_name: str = "auto",
) -> dict[str, Any]:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu")
    train = np.load(train_npz, allow_pickle=True)
    val = np.load(val_npz, allow_pickle=True)

    x_train = selector_features(train["probs_primary"], train["probs_middle"])
    y_train = (train["probs_middle"].argmax(axis=1) == train["labels"]).astype(np.float32)
    x_val = selector_features(val["probs_primary"], val["probs_middle"])

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1.0e-6
    x_train_n = (x_train - mean) / std
    x_val_n = (x_val - mean) / std

    model = TakeoverSelectorMLP(x_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    pos_weight = torch.tensor(float((1.0 - y_train.mean()) / max(y_train.mean(), 1.0e-3)), device=device)
    xt = torch.from_numpy(x_train_n).to(device)
    yt = torch.from_numpy(y_train).to(device)
    best_state = None
    best_val = float("inf")
    xv = torch.from_numpy(x_val_n).to(device)
    yv = torch.from_numpy((val["probs_middle"].argmax(axis=1) == val["labels"]).astype(np.float32)).to(device)
    batch = 512
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(xt.shape[0], device=device)
        for start in range(0, xt.shape[0], batch):
            idx = perm[start : start + batch]
            logit = model(xt[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logit, yt[idx], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(
                nn.functional.binary_cross_entropy_with_logits(model(xv), yv, pos_weight=pos_weight).cpu()
            )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_state,
            "feature_mean": mean.astype(np.float32),
            "feature_std": std.astype(np.float32),
            "in_dim": int(x_train.shape[1]),
            "train_npz": str(train_npz),
            "val_npz": str(val_npz),
        },
        out,
    )
    return {"selector": str(out), "best_val_loss": best_val}


@torch.no_grad()
def apply_selector(
    selector_path: str | Path,
    npz_path: str | Path,
    threshold: float,
    device_name: str = "auto",
) -> dict[str, Any]:
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu")
    bundle = torch.load(selector_path, map_location=device, weights_only=False)
    data = np.load(npz_path, allow_pickle=True)
    feats = selector_features(data["probs_primary"], data["probs_middle"])
    feats = (feats - bundle["feature_mean"]) / bundle["feature_std"]
    model = TakeoverSelectorMLP(int(bundle["in_dim"])).to(device)
    model.load_state_dict(bundle["model"])
    model.eval()
    p_take = torch.sigmoid(model(torch.from_numpy(feats).to(device))).cpu().numpy()
    primary_pred = data["probs_primary"].argmax(axis=1)
    middle_pred = data["probs_middle"].argmax(axis=1)
    labels = data["labels"]
    kinds = data["kind"].astype(str)
    preds = np.where(p_take > float(threshold), middle_pred, primary_pred)
    result = _metrics(labels, preds, kinds)
    result.update(
        {
            "threshold": float(threshold),
            "takeover_rate_indomain": float((preds[kinds == "in_domain"] != primary_pred[kinds == "in_domain"]).mean()),
            "npz": str(npz_path),
        }
    )
    return result


def sweep_thresholds(selector_path: str | Path, val_npz: str | Path, grid: list[float]) -> list[dict[str, Any]]:
    return [apply_selector(selector_path, val_npz, t) for t in grid]


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--train-npz", required=True)
    tr.add_argument("--val-npz", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--epochs", type=int, default=200)

    ev = sub.add_parser("eval")
    ev.add_argument("--selector", required=True)
    ev.add_argument("--npz", required=True)
    ev.add_argument("--threshold", type=float, required=True)

    sw = sub.add_parser("sweep")
    sw.add_argument("--selector", required=True)
    sw.add_argument("--val-npz", required=True)
    sw.add_argument("--grid", nargs="*", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8])

    args = parser.parse_args()
    if args.command == "train":
        result = train_selector(args.train_npz, args.val_npz, args.out, args.epochs)
    elif args.command == "eval":
        result = apply_selector(args.selector, args.npz, args.threshold)
    else:
        result = {"sweep": sweep_thresholds(args.selector, args.val_npz, args.grid)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
