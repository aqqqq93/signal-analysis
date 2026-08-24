"""Three-way takeover selector for the v3 + v4 + v8 active-count stack.

Generalizes the two-way takeover selector: a small model predicts P(correct)
for each of the three classifiers from their softmax vectors, and the decision
picks the highest-scoring model, requiring non-primary models to beat the
primary's score by a margin (optionally a larger margin when the primary
predicts an endpoint count K1/K6, to protect endpoint recall).

Protocol: fit/select ONLY on the train (20260811) and validation (20260812)
seeds; frozen (20260817) / fresh (20260823) seeds are report-only.

Inputs are pairs of export NPZs from export_takeover_data:
  --npz-a  export_*_v3v4.npz  (provides v3 primary + v4 middle probs)
  --npz-b  export_*_v3v8.npz  (provides v8 middle probs; v3 probs duplicated)
The loader asserts per-sample label/kind alignment and identical v3 probs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .train_takeover_selector import _metrics


def load_multiway(npz_paths: list[str | Path]) -> dict[str, np.ndarray]:
    """Load N export NPZs into aligned per-model probabilities.

    The first NPZ provides the primary probs; every NPZ (including the first)
    contributes its middle probs as one ensemble member. All NPZs must share
    identical labels/kinds and identical primary probs. When the exports carry
    ridge-structure TF features (tf_primary/tf_middle arrays), they are
    returned as tf_list aligned with probs_list; otherwise tf_list is None.
    """
    datas = [np.load(p, allow_pickle=True) for p in npz_paths]
    labels = datas[0]["labels"]
    kind = datas[0]["kind"].astype(str)
    primary = datas[0]["probs_primary"]
    for d in datas[1:]:
        if not np.array_equal(d["labels"], labels):
            raise ValueError("Label mismatch between NPZ files.")
        if not np.array_equal(d["kind"].astype(str), kind):
            raise ValueError("Kind mismatch between NPZ files.")
        if not np.allclose(d["probs_primary"], primary, atol=1.0e-6):
            raise ValueError("Primary probs differ between NPZ files.")
    probs_list = [primary] + [d["probs_middle"] for d in datas]
    tf_list = None
    if "tf_primary" in datas[0].files and all("tf_middle" in d.files for d in datas):
        tf_list = [datas[0]["tf_primary"]] + [d["tf_middle"] for d in datas]
    return {"probs_list": probs_list, "labels": labels, "kind": kind, "tf_list": tf_list}


def load_three_way(npz_a: str | Path, npz_b: str | Path) -> dict[str, np.ndarray]:
    """Backward-compatible two-NPZ loader (primary + two members)."""
    return load_multiway([npz_a, npz_b])


def multiway_features(probs_list: list[np.ndarray], tf_list: list[np.ndarray] | None = None) -> np.ndarray:
    """Per-model softmax + engineered features + pairwise disagreement flags.

    When tf_list is given, each model's ridge-structure TF features
    (compute_peak_count_features on its own STFT view) are appended.
    """

    def _eng(probs: np.ndarray) -> np.ndarray:
        s = np.sort(probs, axis=1)
        conf = s[:, -1:]
        margin = s[:, -1:] - s[:, -2:-1]
        entropy = -(probs * np.log(probs + 1.0e-9)).sum(axis=1, keepdims=True)
        return np.concatenate([conf, margin, entropy], axis=1)

    parts: list[np.ndarray] = []
    for probs in probs_list:
        parts.extend([probs, _eng(probs)])
    preds = [probs.argmax(axis=1) for probs in probs_list]
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            parts.append((preds[i] != preds[j]).astype(np.float32)[:, None])
    if tf_list is not None:
        parts.extend(tf_list)
    return np.concatenate(parts, axis=1).astype(np.float32)


class MultiwaySelectorMLP(nn.Module):
    def __init__(self, in_dim: int, n_models: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, n_models),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict_model_choice(
    bundle: dict[str, Any],
    probs_list: list[np.ndarray],
    margin: float,
    endpoint_margin: float | None = None,
    tf_list: list[np.ndarray] | None = None,
    use_calibration: bool = True,
    device_name: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (chosen model index per sample, per-model P(correct) scores).

    Bundles trained with TF features (use_tf_features) require tf_list aligned
    with probs_list. Bundles carrying head_temperatures apply them to the
    logits before the sigmoid unless use_calibration=False.
    """
    if bundle.get("use_tf_features"):
        if tf_list is None:
            raise ValueError("This selector was trained with TF features; tf_list is required.")
        feats = multiway_features(probs_list, tf_list)
    else:
        feats = multiway_features(probs_list)
    if bundle["kind"] == "mlp":
        device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu")
        feats_n = (feats - bundle["feature_mean"]) / bundle["feature_std"]
        model = MultiwaySelectorMLP(int(bundle["in_dim"]), len(probs_list)).to(device)
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(feats_n).to(device))
            temps = bundle.get("head_temperatures")
            if use_calibration and temps is not None:
                logits = logits / torch.as_tensor(np.asarray(temps, dtype=np.float32), device=device)
            scores = torch.sigmoid(logits).cpu().numpy()
    elif bundle["kind"] == "gbm":
        scores = np.stack(
            [gbm.predict_proba(feats)[:, 1] for gbm in bundle["gbm_models"]],
            axis=1,
        )
    else:
        raise ValueError(f"Unknown selector kind: {bundle['kind']}")
    ep_margin = float(margin) if endpoint_margin is None else float(endpoint_margin)
    primary_pred = probs_list[0].argmax(axis=1)
    is_endpoint = (primary_pred == 1) | (primary_pred == 6)  # class idx of K1 / K6
    margins = np.where(is_endpoint, ep_margin, float(margin)).astype(np.float32)[:, None]
    adjusted = scores - np.concatenate([np.zeros_like(margins), np.broadcast_to(margins, (margins.shape[0], scores.shape[1] - 1))], axis=1)
    choice = adjusted.argmax(axis=1)  # ties resolve to primary (index 0)
    return choice, scores


def _fit_head_temperatures(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per-head scalar temperature minimizing binary cross-entropy on the given set."""
    grid = np.arange(0.25, 4.01, 0.05, dtype=np.float32)
    temps = np.ones(logits.shape[1], dtype=np.float32)
    for k in range(logits.shape[1]):
        y = targets[:, k]
        best_t, best_loss = 1.0, float("inf")
        for t in grid:
            p = 1.0 / (1.0 + np.exp(-logits[:, k] / t))
            p = np.clip(p, 1.0e-7, 1.0 - 1.0e-7)
            loss = float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())
            if loss < best_loss:
                best_loss, best_t = loss, float(t)
        temps[k] = best_t
    return temps


def evaluate_bundle(
    bundle: dict[str, Any],
    data: dict[str, np.ndarray],
    margin: float,
    endpoint_margin: float | None = None,
    use_calibration: bool = True,
) -> dict[str, Any]:
    choice, _ = predict_model_choice(
        bundle,
        data["probs_list"],
        margin,
        endpoint_margin,
        tf_list=data.get("tf_list"),
        use_calibration=use_calibration,
    )
    preds_per_model = np.stack([p.argmax(axis=1) for p in data["probs_list"]], axis=1)
    preds = preds_per_model[np.arange(choice.shape[0]), choice]
    labels = data["labels"]
    kinds = data["kind"]
    result = _metrics(labels, preds, kinds)
    indom = kinds == "in_domain"
    result.update(
        {
            "margin": float(margin),
            "endpoint_margin": (None if endpoint_margin is None else float(endpoint_margin)),
            "kind": str(bundle["kind"]),
        }
    )
    for k in range(len(data["probs_list"])):
        key = "pick_rate_primary" if k == 0 else f"pick_rate_member_{k}"
        result[key] = float((choice[indom] == k).mean())
    return result


def train_multiway(
    train_npzs: list[str | Path],
    val_npzs: list[str | Path],
    out_stem: str | Path,
    epochs: int = 200,
    device_name: str = "auto",
) -> dict[str, Any]:
    train = load_multiway(train_npzs)
    val = load_multiway(val_npzs)
    use_tf = train.get("tf_list") is not None and val.get("tf_list") is not None
    x_train = multiway_features(train["probs_list"], train.get("tf_list") if use_tf else None)
    x_val = multiway_features(val["probs_list"], val.get("tf_list") if use_tf else None)
    y_train = np.stack(
        [p.argmax(axis=1) == train["labels"] for p in train["probs_list"]], axis=1
    ).astype(np.float32)
    y_val = np.stack(
        [p.argmax(axis=1) == val["labels"] for p in val["probs_list"]], axis=1
    ).astype(np.float32)
    n_models = len(train["probs_list"])
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # --- MLP (normalized features) ---
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else "cpu")
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1.0e-6
    xt = torch.from_numpy((x_train - mean) / std).to(device)
    yt = torch.from_numpy(y_train).to(device)
    xv = torch.from_numpy((x_val - mean) / std).to(device)
    yv = torch.from_numpy(y_val).to(device)
    pos_weight = ((1.0 - y_train.mean(axis=0)) / np.maximum(y_train.mean(axis=0), 1.0e-3))
    pos_weight_t = torch.from_numpy(pos_weight.astype(np.float32)).to(device)
    model = MultiwaySelectorMLP(x_train.shape[1], n_models).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    best_state = None
    best_val = float("inf")
    batch = 512
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(xt.shape[0], device=device)
        for start in range(0, xt.shape[0], batch):
            idx = perm[start : start + batch]
            loss = nn.functional.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx], pos_weight=pos_weight_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(nn.functional.binary_cross_entropy_with_logits(model(xv), yv, pos_weight=pos_weight_t).cpu())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Per-head temperature scaling fitted on the TRAIN set (val stays selection-only).
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_logits = model(xt).cpu().numpy()
    head_temperatures = _fit_head_temperatures(train_logits, y_train)
    mlp_path = f"{out_stem}_mlp.pt"
    torch.save(
        {
            "kind": "mlp",
            "state_dict": best_state,
            "feature_mean": mean.astype(np.float32),
            "feature_std": std.astype(np.float32),
            "in_dim": int(x_train.shape[1]),
            "n_models": int(n_models),
            "use_tf_features": bool(use_tf),
            "head_temperatures": head_temperatures,
        },
        mlp_path,
    )
    results["mlp"] = {"path": mlp_path, "best_val_loss": best_val, "head_temperatures": head_temperatures.tolist()}

    # --- GBM (raw features, one binary head per model) ---
    from sklearn.ensemble import HistGradientBoostingClassifier

    gbm_models = []
    for k in range(n_models):
        gbm = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.06,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=20260811,
        )
        gbm.fit(x_train, y_train[:, k])
        gbm_models.append(gbm)
    gbm_path = f"{out_stem}_gbm.pt"
    torch.save(
        {
            "kind": "gbm",
            "gbm_models": gbm_models,
            "in_dim": int(x_train.shape[1]),
            "n_models": int(n_models),
            "use_tf_features": bool(use_tf),
        },
        gbm_path,
    )
    val_acc_gbm = [
        float((gbm.predict(x_val) == y_val[:, k]).mean()) for k, gbm in enumerate(gbm_models)
    ]
    results["gbm"] = {"path": gbm_path, "val_head_accuracy": val_acc_gbm}
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train")
    tr.add_argument("--npz", nargs="+", required=True, help="train NPZs, one per ensemble pair (v3vX)")
    tr.add_argument("--val-npz", nargs="+", required=True, help="validation NPZs, same pairs and order")
    tr.add_argument("--out", required=True, help="output stem; writes <stem>_mlp.pt and <stem>_gbm.pt")
    tr.add_argument("--epochs", type=int, default=200)

    ev = sub.add_parser("eval")
    ev.add_argument("--selector", required=True)
    ev.add_argument("--npz", nargs="+", required=True)
    ev.add_argument("--margin", type=float, default=0.0)
    ev.add_argument("--endpoint-margin", type=float, default=None)
    ev.add_argument("--no-calib", action="store_true", help="ignore head_temperatures (ablation)")

    sw = sub.add_parser("sweep")
    sw.add_argument("--selector", required=True)
    sw.add_argument("--npz", nargs="+", required=True)
    sw.add_argument("--margin-grid", nargs="*", type=float, default=[0.0, 0.05, 0.1, 0.15, 0.2])
    sw.add_argument("--endpoint-grid", nargs="*", type=float, default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    sw.add_argument("--no-calib", action="store_true", help="ignore head_temperatures (ablation)")

    args = parser.parse_args()
    if args.command == "train":
        result = train_multiway(args.npz, args.val_npz, args.out, args.epochs)
    elif args.command == "eval":
        bundle = torch.load(args.selector, map_location="cpu", weights_only=False)
        data = load_multiway(args.npz)
        result = evaluate_bundle(bundle, data, args.margin, args.endpoint_margin, use_calibration=not args.no_calib)
    else:
        bundle = torch.load(args.selector, map_location="cpu", weights_only=False)
        data = load_multiway(args.npz)
        rows = []
        for margin in args.margin_grid:
            for ep in args.endpoint_grid:
                if ep < margin:
                    continue  # endpoint margin below the base margin is not a constraint
                rows.append(evaluate_bundle(bundle, data, margin, ep, use_calibration=not args.no_calib))
        result = {"sweep": rows}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
