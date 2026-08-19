from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ifnet_stage1.config import choose_device

from .pipeline import P15PipelineConfig, P15Stage2Pipeline


@dataclass(frozen=True)
class PreparedSignal:
    values: np.ndarray
    source_fs: float
    source_samples: int
    source_duration_s: float
    model_fs: float
    model_samples: int
    plot_fs: float
    model_to_physical_hz: float
    timebase_mode: str


def infer_signal(
    input_npy: str | Path,
    output_dir: str | Path,
    fs: float = 1024.0,
    device_name: str = "auto",
    scenario_hint: str | None = None,
    crossing_checkpoint: str | None = None,
    target_samples: int | None = 1024,
    model_fs: float = 1024.0,
    timebase_mode: str = "duration_normalized",
    active_checkpoint: str = "stage2_iccd/runs/active_count_simple_near_parallel/latest.pt",
    three_checkpoint: str | None = None,
    variable_checkpoint: str | None = None,
) -> dict:
    device = choose_device(device_name)
    signal_np = np.load(input_npy).astype(np.float32)
    if signal_np.ndim != 1:
        raise ValueError(f"Expected a 1D signal array, got shape {signal_np.shape}.")
    prepared = prepare_signal_with_timebase(
        signal_np,
        source_fs=fs,
        target_samples=target_samples,
        model_fs=model_fs,
        timebase_mode=timebase_mode,
    )
    original_samples = prepared.source_samples
    signal_np = prepared.values
    signal = torch.from_numpy(signal_np[None]).to(device)
    n_samples = signal.shape[-1]
    dummy_if = torch.zeros((1, 2, n_samples), dtype=signal.dtype, device=device)
    dummy_components = torch.zeros((1, 2, n_samples), dtype=signal.dtype, device=device)
    batch = {
        "signal": signal,
        "if_hz": dummy_if,
        "clean": signal,
        "components": dummy_components,
        "active_mask": torch.ones((1, 2), dtype=signal.dtype, device=device),
        "scenario": [scenario_hint or "unknown"],
    }
    pipeline = P15Stage2Pipeline(
        P15PipelineConfig(
            active_checkpoint=active_checkpoint,
            use_scenario_hints=scenario_hint is not None,
            crossing_checkpoint=crossing_checkpoint,
            three_checkpoint=three_checkpoint,
            variable_checkpoint=variable_checkpoint,
        ),
        device=device,
    )
    out, route = pipeline.run(
        batch,
        prepared.model_fs,
        scenario_hints=[scenario_hint] if scenario_hint else None,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    refined_if_model = out["refined_if_hz"][0].detach().cpu().numpy()
    identity_if_model = out["identity_stable_if_hz"][0].detach().cpu().numpy()
    refined_if = refined_if_model * prepared.model_to_physical_hz
    identity_if = identity_if_model * prepared.model_to_physical_hz
    plot_if_source = "refined_if_hz" if scenario_hint == "crossing" else "identity_stable_if_hz"
    if_hz = refined_if if plot_if_source == "refined_if_hz" else identity_if
    if_model_hz = refined_if_model if plot_if_source == "refined_if_hz" else identity_if_model
    reconstruction = out.get("reconstruction")
    reconstruction_np = reconstruction[0].detach().cpu().numpy() if reconstruction is not None else None
    active_pred = int(route["active_pred"][0].detach().cpu())
    np.save(out_dir / "p15_if_hz.npy", if_hz.astype(np.float32))
    np.save(out_dir / "p15_active_if_hz.npy", if_hz[:active_pred].astype(np.float32))
    np.save(out_dir / "p15_model_if_hz.npy", if_model_hz.astype(np.float32))
    np.save(out_dir / "p15_refined_if_hz.npy", refined_if.astype(np.float32))
    np.save(out_dir / "p15_identity_stable_if_hz.npy", identity_if.astype(np.float32))
    np.save(out_dir / "p15_refined_model_if_hz.npy", refined_if_model.astype(np.float32))
    np.save(out_dir / "p15_identity_stable_model_if_hz.npy", identity_if_model.astype(np.float32))
    if reconstruction_np is not None:
        np.save(out_dir / "p15_reconstruction.npy", reconstruction_np.astype(np.float32))
    plot_path = out_dir / "p15_inference.png"
    save_inference_plot(
        plot_path,
        signal_np,
        if_hz,
        prepared.plot_fs,
        active_count=active_pred,
        title=f"P2.5 inference ({plot_if_source}, physical Hz)",
        reconstruction=reconstruction_np,
        max_frequency_hz=float(prepared.source_fs) / 2.0,
    )
    payload = {
        "input_npy": str(input_npy),
        "fs": float(prepared.source_fs),
        "original_samples": original_samples,
        "model_samples": int(signal_np.shape[0]),
        "resampled": original_samples != int(signal_np.shape[0]),
        "target_samples": int(target_samples) if target_samples is not None else None,
        "source_duration_s": prepared.source_duration_s,
        "model_fs": prepared.model_fs,
        "plot_fs": prepared.plot_fs,
        "model_to_physical_hz": prepared.model_to_physical_hz,
        "timebase_mode": prepared.timebase_mode,
        "crossing_checkpoint": str(crossing_checkpoint) if crossing_checkpoint else None,
        "active_checkpoint": str(active_checkpoint),
        "three_checkpoint": str(three_checkpoint) if three_checkpoint else None,
        "variable_checkpoint": str(variable_checkpoint) if variable_checkpoint else None,
        "plot_if_source": plot_if_source,
        "branch": route["branch"][0],
        "active_pred": active_pred,
        "active_confidence": float(route["active_confidence"][0].detach().cpu()),
        "active_probs": [float(v) for v in route["active_probs"][0].detach().cpu()],
        "candidate_top2_weights": [float(v) for v in route["candidate_top2_weights"][0].detach().cpu()],
        "candidate_top2_indices": [int(v) for v in route["candidate_top2_indices"][0].detach().cpu()],
        "if_path": str(out_dir / "p15_if_hz.npy"),
        "active_if_path": str(out_dir / "p15_active_if_hz.npy"),
        "model_if_path": str(out_dir / "p15_model_if_hz.npy"),
        "refined_if_path": str(out_dir / "p15_refined_if_hz.npy"),
        "identity_stable_if_path": str(out_dir / "p15_identity_stable_if_hz.npy"),
        "reconstruction_path": str(out_dir / "p15_reconstruction.npy") if reconstruction_np is not None else None,
        "input_reconstruction_snr_db": reconstruction_snr_db_np(signal_np, reconstruction_np) if reconstruction_np is not None else None,
        "plot_path": str(plot_path),
    }
    (out_dir / "p15_inference.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def prepare_signal_with_timebase(
    signal_np: np.ndarray,
    source_fs: float,
    target_samples: int | None = 1024,
    model_fs: float = 1024.0,
    timebase_mode: str = "duration_normalized",
) -> PreparedSignal:
    signal_np = np.asarray(signal_np, dtype=np.float32)
    if signal_np.ndim != 1:
        raise ValueError(f"Expected a 1D signal array, got shape {signal_np.shape}.")
    if signal_np.size < 2:
        raise ValueError("Signal must contain at least two samples.")
    if float(source_fs) <= 0.0 or float(model_fs) <= 0.0:
        raise ValueError("source_fs and model_fs must be positive.")
    if timebase_mode not in {"duration_normalized", "legacy"}:
        raise ValueError(f"Unknown timebase_mode: {timebase_mode}")

    source_samples = int(signal_np.shape[0])
    source_duration_s = source_samples / float(source_fs)
    values = prepare_signal(signal_np, target_samples=target_samples)
    model_samples = int(values.shape[0])
    if timebase_mode == "legacy":
        route_fs = float(source_fs)
        plot_fs = float(source_fs)
        model_to_physical_hz = 1.0
    else:
        route_fs = float(model_fs)
        model_duration_s = model_samples / float(model_fs)
        plot_fs = model_samples / source_duration_s
        model_to_physical_hz = model_duration_s / source_duration_s
    return PreparedSignal(
        values=values,
        source_fs=float(source_fs),
        source_samples=source_samples,
        source_duration_s=float(source_duration_s),
        model_fs=route_fs,
        model_samples=model_samples,
        plot_fs=float(plot_fs),
        model_to_physical_hz=float(model_to_physical_hz),
        timebase_mode=timebase_mode,
    )


def prepare_signal(signal_np: np.ndarray, target_samples: int | None = 1024) -> np.ndarray:
    signal_np = np.asarray(signal_np, dtype=np.float32)
    if target_samples is not None and int(target_samples) > 0 and signal_np.shape[0] != int(target_samples):
        src = np.linspace(0.0, 1.0, signal_np.shape[0], dtype=np.float32)
        dst = np.linspace(0.0, 1.0, int(target_samples), dtype=np.float32)
        signal_np = np.interp(dst, src, signal_np).astype(np.float32)
    return ((signal_np - signal_np.mean()) / max(float(signal_np.std()), 1.0e-6)).astype(np.float32)


def save_inference_plot(
    path: Path,
    signal: np.ndarray,
    if_hz: np.ndarray,
    fs: float,
    active_count: int,
    title: str = "瞬时频率推理结果",
    reconstruction: np.ndarray | None = None,
    max_frequency_hz: float | None = None,
) -> None:
    spec, freq, frame_times = spectrogram_for_plot(signal, fs)
    t = np.arange(signal.shape[-1]) / fs
    if reconstruction is None:
        fig, ax = plt.subplots(figsize=(7.4, 4.4), constrained_layout=True)
        axes = np.asarray([ax])
    else:
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.7), constrained_layout=True)
        ax = axes[0]
    ax.imshow(
        spec,
        origin="lower",
        aspect="auto",
        extent=[frame_times[0], frame_times[-1], float(freq[0]), float(freq[-1])],
        cmap="magma",
        alpha=0.86,
    )
    for idx, curve in enumerate(if_hz[:active_count]):
        ax.plot(t, curve, linewidth=1.45, linestyle="--", label=f"瞬时频率 {idx + 1}")
    ax.set_xlabel("时间（s）")
    ax.set_ylabel("频率（Hz）")
    ax.set_title(title)
    if max_frequency_hz is not None:
        ax.set_ylim(float(freq[0]), min(float(freq[-1]), float(max_frequency_hz)))
    ax.grid(alpha=0.16, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=8)
    if reconstruction is not None:
        axes[1].plot(t, signal, color="#64748b", linewidth=0.80, alpha=0.70, label="实测输入")
        axes[1].plot(t, reconstruction, color="#ffcc33", linewidth=0.95, linestyle="--", label="ICCD 重构")
        axes[1].plot(t, signal - reconstruction, color="#ef4444", linewidth=0.65, alpha=0.60, label="重构残差")
        axes[1].set_xlabel("时间（s）")
        axes[1].set_ylabel("幅值")
        axes[1].set_title(f"时域重构｜输入重构 SNR = {reconstruction_snr_db_np(signal, reconstruction):.2f} dB")
        axes[1].grid(alpha=0.18, linewidth=0.6)
        axes[1].legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def spectrogram_for_plot(signal: np.ndarray, fs: float):
    tensor = torch.from_numpy(signal.astype(np.float32))
    n_fft = 256
    hop = 4
    win = 128
    window = torch.hann_window(win)
    spec = torch.stft(tensor, n_fft=n_fft, hop_length=hop, win_length=win, window=window, center=True, return_complex=True)
    mag = torch.log(spec.abs() + 1.0e-6)
    mag = (mag - mag.mean()) / mag.std().clamp_min(1.0e-5)
    freq = torch.linspace(0.0, fs / 2.0, n_fft // 2 + 1)
    frame_times = torch.arange(mag.shape[-1]) * hop / fs
    return mag.numpy(), freq.numpy(), frame_times.numpy()


def reconstruction_snr_db_np(reference: np.ndarray, estimate: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=np.float32)
    estimate = np.asarray(estimate, dtype=np.float32)
    signal_power = float(np.mean(reference**2) + 1.0e-9)
    noise_power = float(np.mean((reference - estimate) ** 2) + 1.0e-9)
    return float(10.0 * np.log10(signal_power / noise_power))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-npy", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fs", type=float, default=1024.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scenario-hint", default=None)
    parser.add_argument("--crossing-checkpoint", default="stage2_iccd/runs/crossing_first_candidate_p25/latest.pt")
    parser.add_argument("--active-checkpoint", default="stage2_iccd/runs/active_count_simple_near_parallel/latest.pt")
    parser.add_argument("--three-checkpoint", default=None)
    parser.add_argument("--variable-checkpoint", default=None)
    parser.add_argument("--target-samples", type=int, default=1024)
    parser.add_argument("--model-fs", type=float, default=1024.0)
    parser.add_argument("--timebase-mode", choices=["duration_normalized", "legacy"], default="duration_normalized")
    args = parser.parse_args()
    result = infer_signal(
        input_npy=args.input_npy,
        output_dir=args.output_dir,
        fs=args.fs,
        device_name=args.device,
        scenario_hint=args.scenario_hint,
        crossing_checkpoint=args.crossing_checkpoint,
        target_samples=args.target_samples,
        model_fs=args.model_fs,
        timebase_mode=args.timebase_mode,
        active_checkpoint=args.active_checkpoint,
        three_checkpoint=args.three_checkpoint,
        variable_checkpoint=args.variable_checkpoint,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
