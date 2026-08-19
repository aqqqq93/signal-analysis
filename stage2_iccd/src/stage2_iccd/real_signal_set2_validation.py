from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

from ifnet_stage1.config import choose_device

from .infer_p15_signal import prepare_signal_with_timebase, spectrogram_for_plot
from .acmd_safety import evaluate_acmd_safety_gate
from .real_signal_validation import (
    ACTIVE_16,
    ACMD_CHECKPOINT,
    THREE_BRANCH,
    VARIABLE_BRANCH,
    probe_windowed_acmd,
    reconstruct_with_iccd,
    run_or_load_inference,
    stabilize_if_edges,
)


DEFAULT_CONFIG = "stage2_iccd/configs/real_signal_set2_validation.json"
DEFAULT_OUTPUT = "stage2_iccd/runs/real_signal_set2_validation_v1"
STABLE_ACTIVE = "stage2_iccd/runs/active_count_simple_near_parallel/latest.pt"
CROSSING_BRANCH = "stage2_iccd/runs/crossing_first_candidate_p25/latest.pt"

_SIMHEI = Path("C:/Windows/Fonts/simhei.ttf")
if _SIMHEI.exists():
    font_manager.fontManager.addfont(_SIMHEI)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_set2_signal(spec: dict[str, Any], repo: Path) -> tuple[np.ndarray, float, dict[str, Any]]:
    path = (repo / str(spec["signal_path"])).resolve()
    kind = str(spec.get("kind", "mat"))
    if kind == "mat":
        payload = loadmat(path)
        raw = np.asarray(payload[str(spec["signal_key"])])
        if raw.ndim == 2 and raw.shape[0] > 1 and raw.shape[1] > 1:
            raw = raw[:, int(spec.get("channel", 0))]
        signal = np.asarray(raw).reshape(-1).astype(np.float64)
        fs = (
            float(spec["fs"])
            if spec.get("fs") is not None
            else float(np.asarray(payload[str(spec["fs_key"])]).reshape(-1)[0])
        )
    elif kind == "complex_txt":
        values = np.loadtxt(path)
        complex_signal = values[:, 0] + 1j * values[:, 1]
        projection = str(spec.get("complex_projection", "real"))
        if projection == "real":
            signal = complex_signal.real.astype(np.float64)
        elif projection == "imag":
            signal = complex_signal.imag.astype(np.float64)
        elif projection == "magnitude":
            signal = np.abs(complex_signal).astype(np.float64)
        else:
            raise ValueError(f"Unsupported complex projection: {projection}")
        fs = float(spec["fs"])
    else:
        raise ValueError(f"Unsupported data kind: {kind}")

    source_samples = int(signal.size)
    source_fs = float(fs)
    lowpass_hz = spec.get("lowpass_hz")
    if lowpass_hz is not None:
        sos = butter(8, float(lowpass_hz), btype="lowpass", fs=fs, output="sos")
        signal = sosfiltfilt(sos, signal)

    factor = int(spec.get("downsample", 1))
    if factor > 1:
        signal = signal[::factor]
        fs /= factor

    segment = spec.get("segment_s")
    if segment:
        t = np.arange(signal.size, dtype=np.float64) / fs
        mask = (t > float(segment[0])) & (t < float(segment[1]))
        signal = signal[mask]

    if spec.get("add_awgn_db") is not None:
        rng = np.random.default_rng(int(spec.get("random_seed", 0)))
        signal_power = float(np.mean(np.square(signal)))
        noise_power = signal_power / (10.0 ** (float(spec["add_awgn_db"]) / 10.0))
        signal = signal + rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)

    if signal.size < 192:
        raise ValueError(f"{spec['name']} has only {signal.size} samples after preprocessing.")

    meta = {
        "source_path": str(path),
        "source_samples_before_preprocessing": source_samples,
        "source_fs_before_preprocessing": source_fs,
        "samples": int(signal.size),
        "fs": float(fs),
        "duration_s": float(signal.size / fs),
        "preprocessing": {
            "segment_s": segment,
            "lowpass_hz": lowpass_hz,
            "downsample": factor,
            "add_awgn_db": spec.get("add_awgn_db"),
            "complex_projection": spec.get("complex_projection"),
        },
    }
    return signal.astype(np.float32), float(fs), meta


def run_validation(
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT,
    repo_root: str | Path = ".",
    device_name: str = "auto",
    reuse_inference: bool = False,
    names: set[str] | None = None,
) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    config = json.loads((repo / config_path).read_text(encoding="utf-8"))
    out = (repo / output_dir).resolve()
    raw_dir = out / "raw_npy"
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(device_name)
    rows: list[dict[str, Any]] = []

    for spec in config["datasets"]:
        name = str(spec["name"])
        if names and name not in names:
            continue
        print(f"[set2] {name}: loading", flush=True)
        signal, fs, meta = load_set2_signal(spec, repo)
        raw_path = raw_dir / f"{name}.npy"
        np.save(raw_path, signal)
        prepared = prepare_signal_with_timebase(signal, source_fs=fs)
        supported_band = [
            35.0 * prepared.model_to_physical_hz,
            430.0 * prepared.model_to_physical_hz,
        ]

        stable_dir = out / "candidates" / name / "stable_1to2"
        expanded_dir = out / "candidates" / name / "expanded_1to6"
        started = time.perf_counter()
        stable = run_or_load_inference(
            raw_path,
            stable_dir,
            fs,
            device_name,
            reuse=reuse_inference,
            active_checkpoint=str(repo / STABLE_ACTIVE),
        )
        stable_runtime = time.perf_counter() - started
        started = time.perf_counter()
        expanded = run_or_load_inference(
            raw_path,
            expanded_dir,
            fs,
            device_name,
            reuse=reuse_inference,
            active_checkpoint=str(repo / ACTIVE_16),
            three_checkpoint=str(repo / THREE_BRANCH),
            variable_checkpoint=str(repo / VARIABLE_BRANCH),
        )
        expanded_runtime = time.perf_counter() - started

        selected_name, selected, selected_dir, selection_reason = select_guarded_candidate(
            stable,
            expanded,
            stable_dir,
            expanded_dir,
        )
        active_count = int(selected["active_pred"])
        selected_if_model = np.load(selected_dir / "p15_model_if_hz.npy").astype(np.float32)[
            :active_count
        ]
        selected_rec = np.load(selected_dir / "p15_reconstruction.npy").astype(np.float32)
        selected_snr = reconstruction_snr_np(prepared.values, selected_rec)

        acmd_metrics, acmd_if_model = probe_windowed_acmd(
            prepared.values,
            selected_if_model,
            device=device,
            checkpoint=repo / ACMD_CHECKPOINT,
        )
        final_if_model = selected_if_model
        final_rec = selected_rec
        final_snr = selected_snr
        acmd_global_gain = 0.0
        acmd_domain_allowed = str(spec.get("kind", "mat")) != "complex_txt"
        acmd_safety = None
        if acmd_metrics["activated"]:
            candidate_if = stabilize_if_edges(acmd_if_model)
            candidate_rec, candidate_snr = reconstruct_with_iccd(
                torch.from_numpy(prepared.values[None]).to(device),
                candidate_if,
                amplitude_order=16,
                device=device,
            )
            acmd_global_gain = float(candidate_snr - selected_snr)
            acmd_safety = evaluate_acmd_safety_gate(
                prepared.values,
                selected_if_model,
                candidate_if,
                acmd_metrics,
                initial_global_snr_db=selected_snr,
                candidate_global_snr_db=float(candidate_snr),
                domain_allowed=acmd_domain_allowed,
            )
            if acmd_safety["activated"]:
                final_if_model = candidate_if
                final_rec = candidate_rec
                final_snr = float(candidate_snr)
            else:
                acmd_metrics["activated"] = False
                acmd_metrics["decision"] = acmd_safety["decision"]
        acmd_metrics["global_reconstruction_gain_db"] = acmd_global_gain
        acmd_metrics["domain_admission_allowed"] = acmd_domain_allowed
        acmd_metrics["five_part_safety_gate"] = acmd_safety

        final_if_hz = final_if_model * prepared.model_to_physical_hz
        final_dir = out / "final" / name
        final_dir.mkdir(parents=True, exist_ok=True)
        np.save(final_dir / "final_if_hz.npy", final_if_hz.astype(np.float32))
        np.save(final_dir / "final_reconstruction.npy", final_rec.astype(np.float32))

        stable_metrics = candidate_metrics(stable, stable_dir, spec, repo, prepared)
        expanded_metrics = candidate_metrics(expanded, expanded_dir, spec, repo, prepared)
        band_probe = run_band_aware_window_probe(
            spec,
            signal,
            fs,
            out / "band_window_probe" / name,
            repo,
            device_name,
            reuse_inference,
        )
        final_track_metrics = track_quality_metrics(final_if_hz, prepared.plot_fs, fs)
        expected = spec.get("expected_components")
        final_reference = reference_if_metrics(spec, repo, final_if_hz)
        row = {
            "name": name,
            "label_zh": spec["label_zh"],
            **meta,
            "paper_reference": spec.get("paper_reference", ""),
            "expected_components": int(expected) if expected is not None else None,
            "supported_physical_band_hz": supported_band,
            "spectral_energy_coverage": spectral_energy_coverage(signal, fs, supported_band),
            "stable_1to2": {**stable_metrics, "runtime_s": stable_runtime},
            "expanded_1to6": {**expanded_metrics, "runtime_s": expanded_runtime},
            "band_aware_window_probe": band_probe,
            "selected_candidate": selected_name,
            "selection_reason": selection_reason,
            "final_components": int(final_if_hz.shape[0]),
            "final_reconstruction_snr_db": float(final_snr),
            "final_track_quality": final_track_metrics,
            "final_reference_if": final_reference,
            "acmd": acmd_metrics,
            "limitations": case_limitations(spec, supported_band, fs),
        }
        save_case_plot(
            final_dir / "comparison.png",
            prepared.values,
            prepared.plot_fs,
            fs,
            stable,
            stable_dir,
            expanded,
            expanded_dir,
            final_if_hz,
            spec["label_zh"],
        )
        row["plot_path"] = str(final_dir / "comparison.png")
        (final_dir / "metrics.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append(row)
        print(
            f"[set2] {name}: stable K={stable['active_pred']}, expanded K={expanded['active_pred']}, "
            f"selected={selected_name}, final SNR={final_snr:.2f} dB",
            flush=True,
        )

    payload = {
        "stage": "independent real-signal set 2 validation",
        "config": str((repo / config_path).resolve()),
        "output_dir": str(out),
        "summary": summarize(rows),
        "rows": rows,
    }
    (out / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "report_zh.md").write_text(build_report(payload), encoding="utf-8")
    save_summary_plot(rows, out / "validation_summary.png")
    return payload


def select_guarded_candidate(
    stable: dict[str, Any],
    expanded: dict[str, Any],
    stable_dir: Path,
    expanded_dir: Path,
    min_gain_db: float = 0.5,
    min_confidence: float = 0.18,
) -> tuple[str, dict[str, Any], Path, str]:
    gain = float(expanded["input_reconstruction_snr_db"]) - float(
        stable["input_reconstruction_snr_db"]
    )
    confidence = float(expanded["active_confidence"])
    if gain >= min_gain_db and confidence >= min_confidence:
        return (
            "expanded_1to6",
            expanded,
            expanded_dir,
            f"扩展版重构 SNR 提升 {gain:.2f} dB，计数置信度 {confidence:.3f}，通过安全门。",
        )
    return (
        "stable_1to2",
        stable,
        stable_dir,
        f"扩展版收益 {gain:.2f} dB、置信度 {confidence:.3f}，未同时达到 "
        f"{min_gain_db:.2f} dB / {min_confidence:.2f} 的接管门限。",
    )


def run_band_aware_window_probe(
    spec: dict[str, Any],
    signal: np.ndarray,
    fs: float,
    output_dir: Path,
    repo: Path,
    device_name: str,
    reuse_inference: bool,
    max_windows: int = 5,
) -> dict[str, Any] | None:
    window_s = spec.get("band_probe_window_s")
    if window_s is None:
        return None
    window_samples = int(round(float(window_s) * fs))
    if window_samples < 192 or window_samples >= signal.size:
        return None
    possible = signal.size - window_samples
    count = min(int(max_windows), max(1, int(np.ceil(signal.size / window_samples))))
    starts = np.unique(np.rint(np.linspace(0, possible, count)).astype(int))
    rows: list[dict[str, Any]] = []
    raw_dir = output_dir / "raw_npy"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for idx, start in enumerate(starts):
        local = signal[start : start + window_samples]
        raw_path = raw_dir / f"window_{idx:02d}.npy"
        np.save(raw_path, local)
        stable_dir = output_dir / f"window_{idx:02d}" / "stable_1to2"
        expanded_dir = output_dir / f"window_{idx:02d}" / "expanded_1to6"
        stable = run_or_load_inference(
            raw_path,
            stable_dir,
            fs,
            device_name,
            reuse=reuse_inference,
            active_checkpoint=str(repo / STABLE_ACTIVE),
        )
        expanded = run_or_load_inference(
            raw_path,
            expanded_dir,
            fs,
            device_name,
            reuse=reuse_inference,
            active_checkpoint=str(repo / ACTIVE_16),
            three_checkpoint=str(repo / THREE_BRANCH),
            variable_checkpoint=str(repo / VARIABLE_BRANCH),
        )
        selected_name, selected, _, reason = select_guarded_candidate(
            stable,
            expanded,
            stable_dir,
            expanded_dir,
        )
        rows.append(
            {
                "window_index": idx,
                "start_s": float(start / fs),
                "end_s": float((start + window_samples) / fs),
                "stable_count": int(stable["active_pred"]),
                "stable_snr_db": float(stable["input_reconstruction_snr_db"]),
                "expanded_count": int(expanded["active_pred"]),
                "expanded_snr_db": float(expanded["input_reconstruction_snr_db"]),
                "selected": selected_name,
                "selected_count": int(selected["active_pred"]),
                "selected_snr_db": float(selected["input_reconstruction_snr_db"]),
                "selection_reason": reason,
            }
        )
    selected_counts = np.asarray([row["selected_count"] for row in rows], dtype=np.int64)
    expanded_counts = np.asarray([row["expanded_count"] for row in rows], dtype=np.int64)
    expected = spec.get("expected_components")
    return {
        "purpose": "频带适配诊断；仅抽取均匀分布的窗口，不作为整段最终输出。",
        "window_s": float(window_s),
        "window_samples": window_samples,
        "window_count": len(rows),
        "supported_physical_band_hz": [35.0 / float(window_s), 430.0 / float(window_s)],
        "selected_count_median": int(np.rint(np.median(selected_counts))),
        "expanded_count_median": int(np.rint(np.median(expanded_counts))),
        "selected_mean_snr_db": float(np.mean([row["selected_snr_db"] for row in rows])),
        "expanded_mean_snr_db": float(np.mean([row["expanded_snr_db"] for row in rows])),
        "expanded_exact_window_rate": (
            float(np.mean(expanded_counts == int(expected))) if expected is not None else None
        ),
        "rows": rows,
    }


def candidate_metrics(
    payload: dict[str, Any],
    directory: Path,
    spec: dict[str, Any],
    repo: Path,
    prepared: Any,
) -> dict[str, Any]:
    count = int(payload["active_pred"])
    if_model = np.load(directory / "p15_model_if_hz.npy").astype(np.float32)[:count]
    if_hz = if_model * prepared.model_to_physical_hz
    expected = spec.get("expected_components")
    return {
        "branch": payload["branch"],
        "active_pred": count,
        "active_confidence": float(payload["active_confidence"]),
        "reconstruction_snr_db": float(payload["input_reconstruction_snr_db"]),
        "count_error": int(count - int(expected)) if expected is not None else None,
        "track_quality": track_quality_metrics(if_hz, prepared.plot_fs, prepared.source_fs),
        "reference_if": reference_if_metrics(spec, repo, if_hz),
    }


def reference_if_metrics(
    spec: dict[str, Any], repo: Path, predicted_if_hz: np.ndarray
) -> dict[str, Any] | None:
    path = spec.get("reference_if_path")
    if not path:
        return None
    payload = loadmat((repo / str(path)).resolve())
    truth = np.asarray(payload[str(spec["reference_if_key"])]).reshape(-1).astype(np.float64)
    x_truth = np.linspace(0.0, 1.0, truth.size)
    x_pred = np.linspace(0.0, 1.0, predicted_if_hz.shape[-1])
    truth_resampled = np.interp(x_pred, x_truth, truth)
    costs = np.mean(np.abs(predicted_if_hz - truth_resampled[None, :]), axis=1)
    best = int(np.argmin(costs))
    return {
        "type": "随附 ACMP 结果 IFset1",
        "best_track_index": best,
        "mae_hz": float(costs[best]),
        "rmse_hz": float(
            np.sqrt(np.mean(np.square(predicted_if_hz[best] - truth_resampled)))
        ),
        "reference_min_hz": float(np.min(truth_resampled)),
        "reference_max_hz": float(np.max(truth_resampled)),
    }


def track_quality_metrics(if_hz: np.ndarray, plot_fs: float, source_fs: float) -> dict[str, Any]:
    if if_hz.size == 0:
        return {}
    delta = np.diff(if_hz, axis=1)
    jump_threshold = max(0.5, 0.02 * source_fs / 2.0)
    return {
        "median_abs_step_hz": float(np.median(np.abs(delta))),
        "p95_abs_step_hz": float(np.percentile(np.abs(delta), 95.0)),
        "jump_threshold_hz": float(jump_threshold),
        "jump_rate": float(np.mean(np.abs(delta) > jump_threshold)),
        "median_abs_slope_hz_per_s": float(np.median(np.abs(delta)) * plot_fs),
    }


def spectral_energy_coverage(
    signal: np.ndarray, fs: float, supported_band: list[float]
) -> dict[str, float]:
    centered = np.asarray(signal, dtype=np.float64) - float(np.mean(signal))
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(centered.size))) ** 2
    freq = np.fft.rfftfreq(centered.size, d=1.0 / fs)
    low = max(0.0, float(supported_band[0]))
    high = min(float(fs) / 2.0, float(supported_band[1]))
    mask = (freq >= low) & (freq <= high)
    total = float(np.sum(spectrum)) + 1.0e-12
    return {
        "fraction_in_model_band": float(np.sum(spectrum[mask]) / total),
        "effective_low_hz": low,
        "effective_high_hz": high,
    }


def reconstruction_snr_np(reference: np.ndarray, estimate: np.ndarray) -> float:
    signal_power = float(np.mean(np.square(reference))) + 1.0e-9
    residual_power = float(np.mean(np.square(reference - estimate))) + 1.0e-9
    return float(10.0 * np.log10(signal_power / residual_power))


def case_limitations(spec: dict[str, Any], band: list[float], fs: float) -> list[str]:
    items: list[str] = []
    if band[1] < 0.45 * fs:
        items.append("记录时长归一化后，当前模型频带未覆盖完整奈奎斯特频带。")
    if spec.get("kind") == "complex_txt":
        items.append("当前网络仅接受实值输入；实部/虚部代理会折叠正负多普勒，不能保持有符号 IF 身份。")
    if spec.get("expected_components") is None:
        items.append("随附论文或脚本未给出确定分量数，本项不计算计数正确率。")
    if int(spec.get("downsample", 1)) > 1 and spec.get("lowpass_hz") is None:
        items.append("沿用原脚本直接抽取，可能含抗混叠不足带来的频谱折叠。")
    return items


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    known = [row for row in rows if row["expected_components"] is not None]
    stable_exact = sum(
        row["stable_1to2"]["active_pred"] == row["expected_components"] for row in known
    )
    expanded_exact = sum(
        row["expanded_1to6"]["active_pred"] == row["expected_components"] for row in known
    )
    final_exact = sum(row["final_components"] == row["expected_components"] for row in known)
    selected_expanded = [
        row["name"] for row in rows if row["selected_candidate"] == "expanded_1to6"
    ]
    acmd = [row["name"] for row in rows if row["acmd"]["activated"]]
    low_coverage = [
        row["name"]
        for row in rows
        if row["spectral_energy_coverage"]["fraction_in_model_band"] < 0.8
    ]
    probe_known = [
        row
        for row in known
        if row.get("band_aware_window_probe") is not None
        and row["band_aware_window_probe"]["expanded_exact_window_rate"] is not None
    ]
    return {
        "dataset_count": len(rows),
        "known_count_dataset_count": len(known),
        "stable_exact_count_accuracy": stable_exact / max(1, len(known)),
        "expanded_exact_count_accuracy": expanded_exact / max(1, len(known)),
        "guarded_final_exact_count_accuracy": final_exact / max(1, len(known)),
        "expanded_selected": selected_expanded,
        "acmd_activated": acmd,
        "low_model_band_coverage": low_coverage,
        "band_probe_mean_expanded_exact_window_rate": (
            float(
                np.mean(
                    [
                        row["band_aware_window_probe"]["expanded_exact_window_rate"]
                        for row in probe_known
                    ]
                )
            )
            if probe_known
            else None
        ),
        "mean_stable_snr_db": float(
            np.mean([row["stable_1to2"]["reconstruction_snr_db"] for row in rows])
        ),
        "mean_expanded_snr_db": float(
            np.mean([row["expanded_1to6"]["reconstruction_snr_db"] for row in rows])
        ),
        "mean_final_snr_db": float(
            np.mean([row["final_reconstruction_snr_db"] for row in rows])
        ),
    }


def save_case_plot(
    path: Path,
    signal: np.ndarray,
    plot_fs: float,
    source_fs: float,
    stable: dict[str, Any],
    stable_dir: Path,
    expanded: dict[str, Any],
    expanded_dir: Path,
    final_if_hz: np.ndarray,
    label: str,
) -> None:
    spec, freq, frame_times = spectrogram_for_plot(signal, plot_fs)
    t = np.arange(signal.size) / plot_fs
    stable_if = np.load(stable_dir / "p15_active_if_hz.npy")
    expanded_if = np.load(expanded_dir / "p15_active_if_hz.npy")
    series = [
        ("稳定版（1–2）", stable_if, stable),
        ("扩展版（1–6）", expanded_if, expanded),
        ("安全门最终输出", final_if_hz, None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), constrained_layout=True)
    for ax, (title, curves, payload) in zip(axes, series, strict=True):
        ax.imshow(
            spec,
            origin="lower",
            aspect="auto",
            extent=[frame_times[0], frame_times[-1], freq[0], freq[-1]],
            cmap="magma",
            alpha=0.86,
        )
        for idx, curve in enumerate(curves):
            ax.plot(t, curve, linewidth=1.25, linestyle="--", label=f"IF {idx + 1}")
        subtitle = title
        if payload is not None:
            subtitle += (
                f"\nK={payload['active_pred']}，SNR={payload['input_reconstruction_snr_db']:.2f} dB"
            )
        ax.set_title(subtitle)
        ax.set_xlabel("时间（s）")
        ax.set_ylim(0.0, min(float(source_fs) / 2.0, float(freq[-1])))
        ax.grid(alpha=0.15, linewidth=0.5)
    axes[0].set_ylabel("频率（Hz）")
    fig.suptitle(f"{label}｜固定模型独立验证", fontsize=14)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_summary_plot(rows: list[dict[str, Any]], path: Path) -> None:
    labels = [row["label_zh"] for row in rows]
    x = np.arange(len(rows))
    stable_snr = [row["stable_1to2"]["reconstruction_snr_db"] for row in rows]
    expanded_snr = [row["expanded_1to6"]["reconstruction_snr_db"] for row in rows]
    final_snr = [row["final_reconstruction_snr_db"] for row in rows]
    stable_k = [row["stable_1to2"]["active_pred"] for row in rows]
    expanded_k = [row["expanded_1to6"]["active_pred"] for row in rows]
    expected = [
        np.nan if row["expected_components"] is None else row["expected_components"]
        for row in rows
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 8.0), constrained_layout=True)
    width = 0.25
    axes[0].bar(x - width, stable_snr, width, label="稳定版")
    axes[0].bar(x, expanded_snr, width, label="1–6 扩展版")
    axes[0].bar(x + width, final_snr, width, label="安全门最终")
    axes[0].set_ylabel("输入重构 SNR（dB）")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend()
    axes[1].plot(x, stable_k, "o-", label="稳定版计数")
    axes[1].plot(x, expanded_k, "s-", label="1–6 扩展版计数")
    axes[1].plot(x, expected, "k*--", linewidth=1.0, markersize=9, label="论文已知计数")
    axes[1].set_ylabel("分量数 K")
    axes[1].set_ylim(0.5, 6.5)
    axes[1].grid(alpha=0.22)
    axes[1].legend()
    axes[1].set_xticks(x, labels, rotation=28, ha="right")
    fig.suptitle("第二组实测数据：固定模型独立验证汇总", fontsize=15)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def build_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# 第二组实测数据独立验证报告",
        "",
        "## 结论摘要",
        "",
        f"- 共测试 {summary['dataset_count']} 个输入，其中 "
        f"{summary['known_count_dataset_count']} 个有论文明确分量数。",
        f"- 已知计数上的精确率：稳定版 {summary['stable_exact_count_accuracy']:.1%}，"
        f"1–6 扩展版 {summary['expanded_exact_count_accuracy']:.1%}，"
        f"安全门最终输出 {summary['guarded_final_exact_count_accuracy']:.1%}。",
        f"- 平均输入重构 SNR：稳定版 {summary['mean_stable_snr_db']:.2f} dB，"
        f"扩展版 {summary['mean_expanded_snr_db']:.2f} dB，"
        f"安全门最终输出 {summary['mean_final_snr_db']:.2f} dB。",
        f"- 扩展版通过安全门的信号：{', '.join(summary['expanded_selected']) or '无'}。",
        f"- ACMD 最终实际接管：{', '.join(summary['acmd_activated']) or '无'}。",
        (
            f"- 频带适配窗口中，1–6 扩展版的平均逐窗精确计数率为 "
            f"{summary['band_probe_mean_expanded_exact_window_rate']:.1%}。"
            if summary["band_probe_mean_expanded_exact_window_rate"] is not None
            else "- 未执行频带适配窗口诊断。"
        ),
        "",
        "## 关键判断",
        "",
        "- **已验证较好：转子信号 1。** 原始与 5 dB 压力测试均正确判断为 1 个分量；"
        f"相对随附 ACMP `IFset1` 的 IF MAE 分别为 "
        f"{next(row for row in payload['rows'] if row['name'] == 'rotor_1_raw')['final_reference_if']['mae_hz']:.2f} Hz "
        f"和 {next(row for row in payload['rows'] if row['name'] == 'rotor_1_noisy_5db')['final_reference_if']['mae_hz']:.2f} Hz。",
        "- **部分有效：虎鲸 S2。** 1–6 版把计数从 2 修正到论文的 5，但整段入口的模型频带能量覆盖仅 "
        f"{next(row for row in payload['rows'] if row['name'] == 'orca_s2')['spectral_energy_coverage']['fraction_in_model_band']:.1%}，"
        "IF 仍存在台阶和混叠，不能只凭 K=5 判定分解正确。",
        "- **明确不足：五阶转子与三目标雷达。** 五阶转子整段仅预测 4，安全门回退为 2；"
        "雷达实部、虚部均只预测 2，且无法保持正负多普勒身份。",
        "- **短窗不是直接答案。** 频带窗口明显提高重构 SNR，但已知计数的平均逐窗精确率仅 "
        f"{summary['band_probe_mean_expanded_exact_window_rate']:.1%}，多数海洋声和五阶转子窗口饱和到 K=6；"
        "必须加入跨窗持续性与残差显著性约束。",
        "- **ACMD 门控有效避免了误接管。** 雷达实部代理上的 ACMD 候选全记录重构可提升 "
        f"{next(row for row in payload['rows'] if row['name'] == 'radar_real_proxy')['acmd']['global_reconstruction_gain_db']:.2f} dB，"
        "但因复数/有符号 IF 领域不匹配，被领域准入门拒绝。",
        "",
        "## 分数据结果",
        "",
        "| 数据 | 论文 K | 稳定版 K / SNR | 1–6 版 K / SNR | 最终 K / SNR | 频带窗扩展版 K / SNR | 模型频带能量覆盖 | ACMD |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        expected = "未知" if row["expected_components"] is None else str(row["expected_components"])
        probe = row.get("band_aware_window_probe")
        probe_text = (
            f"{probe['expanded_count_median']} / {probe['expanded_mean_snr_db']:.2f}"
            if probe is not None
            else "—"
        )
        lines.append(
            f"| {row['label_zh']} | {expected} | "
            f"{row['stable_1to2']['active_pred']} / {row['stable_1to2']['reconstruction_snr_db']:.2f} | "
            f"{row['expanded_1to6']['active_pred']} / {row['expanded_1to6']['reconstruction_snr_db']:.2f} | "
            f"{row['final_components']} / {row['final_reconstruction_snr_db']:.2f} | "
            f"{probe_text} | "
            f"{row['spectral_energy_coverage']['fraction_in_model_band']:.1%} | "
            f"{'接管' if row['acmd']['activated'] else '旁路'} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 重构 SNR 是“输入可解释程度”，不是无真值条件下的分量正确率；必须和计数、IF 连续性及论文先验一起判断。",
            "- 海洋声数据的主要风险是物理频带跨度远高于现有训练域，短记录经时长归一化后尤其容易出现模型频带覆盖不足。",
            "- 雷达数据原本为复数并包含正负多普勒。当前实值网络只能测试实部/虚部代理，不能视为完成了复数 ICCD 验证。",
            "- ACMD 采用“窗口收益 + 全记录收益”两级门控；任何一级未通过都不覆盖神经网络输出。",
            "",
            "## 下一步建议",
            "",
            "1. **P0：频率循环数自适应入口。** 先由低分辨率 TFR 估计有效频带，再选择窗口长度或滤波器组，"
            "使每个目标分量在单窗内约有 35–430 个周期；海洋声采用多频带分析，长转子采用重叠长窗。"
            "严禁把整段任意时长信号直接压到 1024 点。",
            "2. **P0：跨窗计数与身份融合。** 不对单窗 K 直接投票；用脊线距离和匈牙利匹配连接轨迹，"
            "按跨窗持续时间、谱能量和新增分量带来的残差 SNR 增益联合裁剪。建议分量接收门限："
            "至少覆盖 60% 有效窗口，或在短时事件中带来 ≥0.3 dB 的局部残差收益。",
            "3. **P1：重训 active-count 1–6。** 增加五阶谐波、弱分量、近频、交叉、高频海洋声、"
            "低频长记录及纯噪声/域外拒识样本；对 K=4–6 使用类均衡或 focal loss，并做温度校准。"
            "下一轮留出集目标建议：精确计数 ≥70%，±1 计数 ≥90%，K=6 饱和误报率 <10%。",
            "4. **P1：复数雷达专用入口。** 输入 I/Q 双通道，输出有符号 IF；损失加入共轭一致性、"
            "正负频率约束和交叉后的身份连续性。完成前，雷达结果只能称为“实值代理诊断”。",
            "5. **P2：ACMD 保持候选而非无条件串联。** 接管需同时通过领域准入、逐窗收益、"
            "全记录收益、脊线一致性和 IF 粗糙度不恶化五个门；长记录、海洋声和复数雷达分别训练精修器。",
            "6. **P2：转子 IF 校准。** 用随附 `IFset1` 做弱监督物理 Hz 校准，优先消除 20–25 Hz "
            "上边界截断；目标是单转子 IF MAE 从约 0.97 Hz 降到 0.5 Hz 以下。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate the fixed Stage2 pipeline on real-signal set 2.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-inference", action="store_true")
    parser.add_argument("--names", nargs="*", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_validation(
        config_path=args.config,
        output_dir=args.output_dir,
        repo_root=args.repo_root,
        device_name=args.device,
        reuse_inference=args.reuse_inference,
        names=set(args.names) if args.names else None,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
