from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

from ifnet_stage1.config import choose_device, load_config
from ifnet_stage1.simulation import ChirpSimulator, sim_config_from_dict
from ifnet_stage1.tf import feature_channels, log_spectrogram, stft_config_from_dict

from .active_count import (
    ActiveCountClassifier,
    active_count_config_from_dict,
    active_count_labels,
    active_count_names,
    active_count_metrics,
    hierarchical_level1_labels,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = int(cfg.get("seed", 0))
    set_seed(seed)
    device = choose_device(str(cfg.get("device", "auto")))
    run_dir = Path(cfg.get("run_dir", "stage2_iccd/runs/active_count"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    sim_cfg = sim_config_from_dict(cfg["data"])
    stft_cfg = stft_config_from_dict(cfg["stft"])
    model_cfg = active_count_config_from_dict(cfg.get("active_count"))
    names = active_count_names(
        model_cfg.num_classes,
        include_reject_class=model_cfg.include_reject_class,
    )
    train_cfg = cfg["train"]

    simulator = ChirpSimulator(sim_cfg, seed=seed)
    model = ActiveCountClassifier(feature_channels(stft_cfg), model_cfg, num_classes=len(names)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 4.0e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1.0e-5)),
    )
    init_from = train_cfg.get("init_from")
    if init_from:
        init_ckpt = torch.load(init_from, map_location=device, weights_only=False)
        loaded, skipped = load_compatible_state(model, init_ckpt["model"])
        print(f"Initialized {loaded} tensors from {init_from}; skipped {skipped} incompatible tensors.")

    start_step = 0
    resume_path = train_cfg.get("resume")
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except (KeyError, ValueError, RuntimeError):
            print("Optimizer state is incompatible with the current model; restarting optimizer.")
        start_step = int(ckpt.get("step", 0))

    batch_size = int(train_cfg.get("batch_size", 32))
    steps = int(train_cfg.get("steps", 1200))
    print_every = int(train_cfg.get("print_every", 50))
    save_every = int(train_cfg.get("save_every", 300))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    class_weights = _class_weights(train_cfg, device)
    history = []

    pbar = trange(1, steps + 1, desc="active-count")
    for local_step in pbar:
        step = start_step + local_step
        model.train()
        batch = simulator.generate_batch(batch_size, device=device)
        ood_mask = inject_ood_samples(
            batch,
            probability=float(train_cfg.get("ood_probability", 0.0)),
            simulator=simulator,
        )
        feats, _ = log_spectrogram(batch["signal"], stft_cfg, sim_cfg.fs)
        labels = active_count_labels(
            batch["active_mask"],
            num_classes=len(names),
            include_reject_class=model_cfg.include_reject_class,
        )

        if model_cfg.hierarchical:
            level1_logits, _, logits = model.forward_hierarchical(feats)
            level1_loss = F.cross_entropy(level1_logits, hierarchical_level1_labels(labels))
        else:
            logits = model(feats)
            level1_loss = torch.zeros((), device=device)
        loss_ce = focal_cross_entropy(
            logits,
            labels,
            weight=class_weights,
            gamma=float(train_cfg.get("focal_gamma", 0.0)),
            label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
        )
        count_axis = torch.arange(
            0 if model_cfg.include_reject_class else 1,
            logits.shape[1] if model_cfg.include_reject_class else logits.shape[1] + 1,
            device=device,
            dtype=logits.dtype,
        )
        expected_count = (torch.softmax(logits, dim=1) * count_axis.view(1, -1)).sum(dim=1)
        target_count = labels.to(logits.dtype) + (0.0 if model_cfg.include_reject_class else 1.0)
        ordinal_loss = F.smooth_l1_loss(expected_count, target_count)
        cdf_loss = ordinal_cdf_loss(logits, labels)
        neighbor_margin_loss = middle_neighbor_margin_loss(
            logits,
            labels,
            include_reject_class=model_cfg.include_reject_class,
            margin=float(train_cfg.get("middle_neighbor_margin", 0.35)),
        )
        loss = (
            loss_ce
            + float(train_cfg.get("ordinal_weight", 0.0)) * ordinal_loss
            + float(train_cfg.get("cdf_weight", 0.0)) * cdf_loss
            + float(train_cfg.get("middle_neighbor_margin_weight", 0.0))
            * neighbor_margin_loss
            + float(train_cfg.get("level1_weight", 0.3)) * level1_loss
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        metrics = active_count_metrics(logits.detach(), labels, names=names)
        metrics.update(
            {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "cross_entropy": float(loss_ce.detach().cpu()),
                "ordinal_loss": float(ordinal_loss.detach().cpu()),
                "cdf_loss": float(cdf_loss.detach().cpu()),
                "middle_neighbor_margin_loss": float(neighbor_margin_loss.detach().cpu()),
                "level1_loss": float(level1_loss.detach().cpu()),
                "ood_fraction": float(ood_mask.float().mean().detach().cpu()),
            }
        )
        history.append(metrics)
        pbar.set_postfix(loss=f"{metrics['loss']:.4f}", acc=f"{metrics['accuracy']:.3f}", conf=f"{metrics['confidence']:.3f}")

        if step % print_every == 0:
            val = evaluate(
                model,
                simulator,
                stft_cfg,
                sim_cfg.fs,
                batch_size,
                int(train_cfg.get("val_batches", 8)),
                device,
                names,
                include_reject_class=model_cfg.include_reject_class,
                ood_probability=float(train_cfg.get("val_ood_probability", train_cfg.get("ood_probability", 0.0))),
            )
            metrics.update({f"val_{key}": value for key, value in val.items()})
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")

        if step % save_every == 0 or local_step == steps:
            save_checkpoint(run_dir / "latest.pt", model, optimizer, cfg, model_cfg, step, names)
            save_checkpoint(run_dir / f"step_{step:06d}.pt", model, optimizer, cfg, model_cfg, step, names)

    return {"run_dir": str(run_dir), "last": history[-1] if history else {}}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    simulator: ChirpSimulator,
    stft_cfg,
    fs: float,
    batch_size: int,
    num_batches: int,
    device: torch.device,
    names: tuple[str, ...],
    include_reject_class: bool = False,
    ood_probability: float = 0.0,
) -> dict[str, float]:
    model.eval()
    losses = []
    rows = []
    for _ in range(num_batches):
        batch = simulator.generate_batch(batch_size, device=device)
        inject_ood_samples(batch, probability=ood_probability, simulator=simulator)
        feats, _ = log_spectrogram(batch["signal"], stft_cfg, fs)
        labels = active_count_labels(
            batch["active_mask"],
            num_classes=len(names),
            include_reject_class=include_reject_class,
        )
        logits = model(feats)
        losses.append(F.cross_entropy(logits, labels).detach())
        rows.append(active_count_metrics(logits, labels, names=names))
    merged = {key: float(np.nanmean([row[key] for row in rows])) for key in rows[0]}
    merged["loss"] = float(torch.stack(losses).mean().cpu())
    return merged


def save_checkpoint(path: Path, model, optimizer, cfg: dict[str, Any], model_cfg, step: int, names: tuple[str, ...]) -> None:
    torch.save(
        {
            "step": step,
            "config": cfg,
            "active_count_names": names,
            "model_cfg": model_cfg.__dict__,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def _class_weights(train_cfg: dict[str, Any], device: torch.device) -> torch.Tensor | None:
    raw = train_cfg.get("class_weights")
    if not raw:
        return None
    include_reject = "reject" in raw
    num_classes = len(raw) if all(str(key).startswith("active_") or str(key) == "reject" for key in raw) else int(train_cfg.get("num_classes", 2))
    names = active_count_names(num_classes, include_reject_class=include_reject)
    values = [float(raw.get(name, 1.0)) for name in names]
    return torch.tensor(values, dtype=torch.float32, device=device)


def focal_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weight: torch.Tensor | None = None,
    gamma: float = 0.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    ce = F.cross_entropy(
        logits,
        labels,
        weight=weight,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    if gamma <= 0.0:
        return ce.mean()
    pt = torch.softmax(logits, dim=1).gather(1, labels[:, None]).squeeze(1)
    return (((1.0 - pt).clamp_min(0.0) ** float(gamma)) * ce).mean()


def ordinal_cdf_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Earth-mover-style loss that penalizes distant count errors more strongly."""

    probabilities = torch.softmax(logits, dim=1)
    target = F.one_hot(labels, num_classes=logits.shape[1]).to(probabilities.dtype)
    return (probabilities.cumsum(dim=1) - target.cumsum(dim=1)).pow(2).mean()


def middle_neighbor_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    include_reject_class: bool,
    margin: float,
) -> torch.Tensor:
    """Sharpen K=2–5 against their immediately adjacent classes."""

    count = labels if include_reject_class else labels + 1
    middle = (count >= 2) & (count <= 5)
    if not bool(middle.any()):
        return logits.new_tensor(0.0)
    selected_logits = logits[middle]
    selected_labels = labels[middle]
    true_logits = selected_logits.gather(1, selected_labels[:, None]).squeeze(1)
    losses = []
    for delta in (-1, 1):
        neighbor = selected_labels + delta
        valid = (neighbor >= 0) & (neighbor < logits.shape[1])
        if bool(valid.any()):
            neighbor_logits = selected_logits[valid].gather(
                1,
                neighbor[valid, None],
            ).squeeze(1)
            losses.append(F.relu(float(margin) - true_logits[valid] + neighbor_logits))
    if not losses:
        return logits.new_tensor(0.0)
    return torch.cat(losses).mean()


def inject_ood_samples(
    batch: dict[str, Any],
    probability: float,
    simulator: ChirpSimulator,
) -> torch.Tensor:
    signal = batch["signal"]
    mask = torch.rand(signal.shape[0], device=signal.device) < float(probability)
    if not bool(mask.any()):
        return mask
    n_samples = signal.shape[-1]
    u = torch.linspace(0.0, 1.0, n_samples, device=signal.device)
    for index in torch.where(mask)[0].tolist():
        kind = int(torch.randint(0, 5, (), device=signal.device).item())
        noise = torch.randn(n_samples, device=signal.device)
        if kind == 0:
            value = noise
        elif kind == 1:
            value = 0.8 * noise + 2.0 * (torch.rand(n_samples, device=signal.device) < 0.01).float() * torch.randn(n_samples, device=signal.device)
        elif kind == 2:
            value = noise + 1.5 * (u - 0.5) + 0.8 * torch.sin(2.0 * torch.pi * 2.0 * u)
        elif kind == 3:
            # A stationary narrow-band interferer is out-of-domain for the
            # requested non-stationary component count.
            cycles = float(torch.empty((), device=signal.device).uniform_(4.0, 24.0))
            value = 0.8 * torch.sin(2.0 * torch.pi * cycles * u) + 0.6 * noise
        else:
            envelope = torch.exp(-0.5 * ((u - 0.5) / 0.05).pow(2))
            value = envelope * noise + 0.35 * torch.randn(n_samples, device=signal.device)
        value = (value - value.mean()) / value.std().clamp_min(1.0e-6)
        signal[index] = value
    batch["active_mask"][mask] = 0.0
    batch["clean"][mask] = 0.0
    batch["components"][mask] = 0.0
    batch["scenario"] = [
        "ood_reject" if bool(mask[idx]) else name
        for idx, name in enumerate(batch["scenario"])
    ]
    return mask


def load_compatible_state(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
) -> tuple[int, int]:
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    model.load_state_dict(compatible, strict=False)
    copied_rows = 0
    current = model.state_dict()
    for key in ("classifier.1.weight", "classifier.1.bias", "classifier.0.weight", "classifier.0.bias"):
        if key not in state or key not in current:
            continue
        source = state[key]
        target = current[key]
        if (
            target.ndim == source.ndim
            and target.shape[0] == source.shape[0] + 1
            and tuple(target.shape[1:]) == tuple(source.shape[1:])
        ):
            target = target.clone()
            target[1:] = source
            target[0] = source.mean(dim=0) if source.ndim > 1 else source.mean()
            compatible[key] = target
            copied_rows += 1
    if copied_rows:
        model.load_state_dict(compatible, strict=False)
    return len(compatible), len(state) - len(compatible) + copied_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage2_iccd/configs/active_count_simple.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["train"]["steps"] = args.steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.run_dir is not None:
        cfg["run_dir"] = args.run_dir
    if args.resume is not None:
        cfg["train"]["resume"] = args.resume

    result = train_from_config(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
