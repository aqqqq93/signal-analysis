"""Diagnostic probes for the next selector-improvement direction (offline, read-only).

Probe A — learning curve: is the three-way selector data-limited?
  Trains the MLP on 25%/50%/100% of the existing train NPZ (same hyperparams)
  and reports val overall accuracy at the admitted margin rule. A steep curve
  justifies exporting more training seeds; a flat curve points at feature limits.

Probe B — ceiling check: would a 4th ensemble member (v5) raise the oracle?
  Computes 3-way (v3+v4+v8) vs 4-way (v3+v4+v5+v8) oracle on frozen/fresh NPZs.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

sys.path.insert(0, "stage2_iccd/src")
from stage2_iccd.train_multiway_selector import (
    MultiwaySelectorMLP,
    load_three_way,
    multiway_features,
    predict_model_choice,
)
from stage2_iccd.train_takeover_selector import _metrics


def _fit_mlp(x_train, y_train, x_val, y_val, epochs=200, seed=0):
    torch.manual_seed(seed)
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1.0e-6
    xt = torch.from_numpy((x_train - mean) / std)
    yt = torch.from_numpy(y_train)
    xv = torch.from_numpy((x_val - mean) / std)
    yv = torch.from_numpy(y_val)
    pos = ((1.0 - y_train.mean(axis=0)) / np.maximum(y_train.mean(axis=0), 1.0e-3)).astype(np.float32)
    model = MultiwaySelectorMLP(x_train.shape[1], y_train.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    best, best_state = float("inf"), None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(xt.shape[0])
        for s in range(0, xt.shape[0], 512):
            idx = perm[s : s + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(xt[idx]), yt[idx], pos_weight=torch.from_numpy(pos)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(
                torch.nn.functional.binary_cross_entropy_with_logits(model(xv), yv, pos_weight=torch.from_numpy(pos))
            )
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    return {"kind": "mlp", "state_dict": best_state, "feature_mean": mean.astype(np.float32),
            "feature_std": std.astype(np.float32), "in_dim": int(x_train.shape[1]), "n_models": 3}


def main() -> None:
    OUT = "stage2_iccd/runs/takeover"
    train = load_three_way(f"{OUT}/export_train_v3v4.npz", f"{OUT}/export_train_v3v8.npz")
    val = load_three_way(f"{OUT}/export_val_v3v4.npz", f"{OUT}/export_val_v3v8.npz")
    x_train = multiway_features(train["probs_list"])
    x_val = multiway_features(val["probs_list"])
    y_train = np.stack([p.argmax(1) == train["labels"] for p in train["probs_list"]], axis=1).astype(np.float32)
    y_val = np.stack([p.argmax(1) == val["labels"] for p in val["probs_list"]], axis=1).astype(np.float32)

    print("=== Probe A: learning curve (val overall @ margin 0.2) ===")
    rng = np.random.RandomState(0)
    n = x_train.shape[0]
    for frac in (0.25, 0.5, 1.0):
        k = int(n * frac)
        idx = rng.choice(n, size=k, replace=False) if frac < 1.0 else np.arange(n)
        bundle = _fit_mlp(x_train[idx], y_train[idx], x_val, y_val, epochs=200)
        r = _eval(bundle, val, 0.2, 0.2)
        print(f"  frac={frac:.2f} (n={k}): val overall={r['overall_accuracy_indomain']:.4f} k2-5={r['k2_to_k5_accuracy']:.4f} ood={r['ood_reject_recall']:.4f}")

    print("=== Probe B: oracle ceiling with 4th member (v5) ===")
    for seed in ("frozen", "fresh"):
        a = np.load(f"{OUT}/export_{seed}_v3v4.npz", allow_pickle=True)
        b5 = np.load(f"{OUT}/export_{seed}_v3v5.npz", allow_pickle=True)
        b8 = np.load(f"{OUT}/export_{seed}_v3v8.npz", allow_pickle=True)
        aligned = np.array_equal(a["labels"], b5["labels"]) and np.array_equal(a["labels"], b8["labels"])
        lab = a["labels"]
        kind = a["kind"].astype(str)
        indom = kind == "in_domain"
        mid = indom & (lab >= 2) & (lab <= 5)
        preds = [a["probs_primary"].argmax(1), a["probs_middle"].argmax(1), b5["probs_middle"].argmax(1), b8["probs_middle"].argmax(1)]
        def oracle(idxs, m):
            hit = np.zeros(m.sum(), dtype=bool)
            for i in idxs:
                hit |= preds[i][m] == lab[m]
            return float(hit.mean())
        o3 = oracle([0, 1, 3], indom); o4 = oracle([0, 1, 2, 3], indom)
        o3m = oracle([0, 1, 3], mid); o4m = oracle([0, 1, 2, 3], mid)
        print(f"  {seed}: aligned={aligned} overall oracle3={o3:.4f} oracle4={o4:.4f} (+{o4-o3:.4f}) | K2-5 oracle3={o3m:.4f} oracle4={o4m:.4f} (+{o4m-o3m:.4f})")


def _eval(bundle, data, margin, ep):
    choice, _ = predict_model_choice(bundle, data["probs_list"], margin, ep)
    preds_pm = np.stack([p.argmax(1) for p in data["probs_list"]], axis=1)
    preds = preds_pm[np.arange(len(choice)), choice]
    return _metrics(data["labels"], preds, data["kind"].astype(str))


if __name__ == "__main__":
    main()
