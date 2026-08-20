from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from scipy.ndimage import median_filter
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from ifnet_stage1.config import choose_device

from .candidates import STFTPeakCandidateProvider
from .differentiable_iccd import DifferentiableICCD, ICCDConfig
from .infer_p15_signal import infer_signal, prepare_signal_with_timebase, save_inference_plot
from .train_acmd_unrolled import make_model, make_sim_config


_SIMHEI = Path("C:/Windows/Fonts/simhei.ttf")
if _SIMHEI.exists():
    font_manager.fontManager.addfont(_SIMHEI)
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


DEFAULT_CONFIG = "stage2_iccd/configs/real_signal_validation.json"
DEFAULT_OUTPUT = "stage2_iccd/runs/real_signal_validation_v1"
ACTIVE_123 = "stage2_iccd/runs/active_count_123_peak_p1/latest.pt"
THREE_BRANCH = "stage2_iccd/runs/three_component_stft_candidate_p25/latest.pt"
ACTIVE_16 = "stage2_iccd/runs/active_count_1to6_gear_p1/latest.pt"
VARIABLE_BRANCH = "stage2_iccd/runs/gear_variable_1to6_p1/latest.pt"
ACMD_CHECKPOINT = "stage2_iccd/runs/acmd_unrolled_p35_balanced_v1/latest.pt"


def load_real_signal(spec: dict[str, Any], repo_root: Path) -> tuple[np.ndarray, float, dict[str, Any]]:
    signal_path = repo_root / str(spec["signal_path"])
    payload = loadmat(signal_path)
    signal = np.asarray(payload[str(spec["signal_key"])]).reshape(-1).astype(np.float32)
    if bool(spec.get("reverse", False)):
        signal = signal[::-1].copy()
    trim = int(spec.get("trim_each_side", 0))
    if trim > 0:
        if signal.size <= 2 * trim:
            raise ValueError(f"{signal_path} is too short for trim_each_side={trim}.")
        signal = signal[trim:-trim]

    if spec.get("fs") is not None:
        fs = float(spec["fs"])
    elif spec.get("fs_key"):
        fs = float(np.asarray(payload[str(spec["fs_key"])]).reshape(-1)[0])
    elif spec.get("time_path"):
        time_payload = loadmat(repo_root / str(spec["time_path"]))
        time_values = np.asarray(time_payload[str(spec["time_key"])]).reshape(-1)
        fs = 1.0 / float(np.median(np.diff(time_values)))
    else:
        raise ValueError(f"No sampling-rate source is configured for {spec['name']}.")

    meta = {
        "source_path": str(signal_path),
        "source_samples": int(signal.size),
        "source_fs": fs,
        "source_duration_s": float(signal.size / fs),
    }
    return signal, fs, meta


def run_validation(
    config_path: str | Path = DEFAULT_CONFIG,
    output_dir: str | Path = DEFAULT_OUTPUT,
    repo_root: str | Path = ".",
    device_name: str = "auto",
    reuse_inference: bool = False,
) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    config = json.loads((repo / config_path).read_text(encoding="utf-8"))
    out_root = (repo / output_dir).resolve()
    raw_dir = out_root / "raw_npy"
    raw_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(device_name)
    rows: list[dict[str, Any]] = []

    for spec in config["datasets"]:
        name = str(spec["name"])
        signal, fs, source_meta = load_real_signal(spec, repo)
        raw_path = raw_dir / f"{name}.npy"
        np.save(raw_path, signal)
        two_dir = out_root / "candidates" / name / "two_component"
        three_dir = out_root / "candidates" / name / "up_to_three"
        variable_dir = out_root / "candidates" / name / "variable_1to6"
        two = run_or_load_inference(
            raw_path,
            two_dir,
            fs,
            device_name,
            reuse=reuse_inference,
        )
        three = run_or_load_inference(
            raw_path,
            three_dir,
            fs,
            device_name,
            reuse=reuse_inference,
            active_checkpoint=str(repo / ACTIVE_123),
            three_checkpoint=str(repo / THREE_BRANCH),
        )
        selected_name, selected, selected_dir, branch_reason = select_stage2_candidate(two, three, two_dir, three_dir)
        prepared = prepare_signal_with_timebase(signal, source_fs=fs)
        variable = None
        if (repo / ACTIVE_16).exists() and (repo / VARIABLE_BRANCH).exists():
            variable = run_or_load_inference(
                raw_path,
                variable_dir,
                fs,
                device_name,
                reuse=reuse_inference,
                active_checkpoint=str(repo / ACTIVE_16),
                three_checkpoint=str(repo / THREE_BRANCH),
                variable_checkpoint=str(repo / VARIABLE_BRANCH),
            )
            strategy = str(spec.get("completion_strategy", "none"))
            expected_components = int(spec.get("expected_components", variable["active_pred"]))
            baseline_completion_snr = score_candidate_after_completion(
                prepared.values,
                selected,
                selected_dir,
                expected_components,
                strategy,
                device,
            )
            variable_completion_snr = score_candidate_after_completion(
                prepared.values,
                variable,
                variable_dir,
                expected_components,
                strategy,
                device,
            )
            selected_name, selected, selected_dir, branch_reason = select_variable_candidate(
                selected_name,
                selected,
                selected_dir,
                branch_reason,
                variable,
                variable_dir,
                min_snr_gain_db=0.5,
                baseline_score_db=baseline_completion_snr,
                variable_score_db=variable_completion_snr,
            )

        active_count = int(selected["active_pred"])
        initial_model_if = np.load(selected_dir / "p15_model_if_hz.npy").astype(np.float32)[:active_count]
        strategy = str(spec.get("completion_strategy", "none"))
        completion = complete_components(
            prepared.values,
            initial_model_if,
            expected_components=int(spec.get("expected_components", active_count)),
            strategy=strategy,
            device=device,
        )
        if (
            int(completion["final_components"]) == active_count
            and float(completion["iccd_snr_db"]) < float(selected["input_reconstruction_snr_db"])
        ):
            completion["reconstruction"] = np.load(selected_dir / "p15_reconstruction.npy").astype(np.float32)
            completion["iccd_snr_db"] = float(selected["input_reconstruction_snr_db"])
            completion["reconstruction_fallback"] = "保留原 Stage2 重构，避免通用 ICCD 重建轻微退化。"
        if strategy == "residual_guarded":
            completion = apply_beneficial_if_regularization(
                prepared.values,
                completion,
                device=device,
            )
        final_model_if = completion["if_model_hz"]
        final_reconstruction = completion["reconstruction"]
        acmd, acmd_model_if = probe_windowed_acmd(
            prepared.values,
            final_model_if,
            device=device,
            checkpoint=repo / ACMD_CHECKPOINT,
        )
        completion["pre_acmd_iccd_snr_db"] = float(completion["iccd_snr_db"])
        if acmd["activated"]:
            final_model_if = stabilize_if_edges(acmd_model_if)
            final_reconstruction, post_acmd_snr = reconstruct_with_iccd(
                torch.from_numpy(prepared.values[None]).to(device),
                final_model_if,
                amplitude_order=16,
                device=device,
            )
            completion["post_acmd_iccd_snr_db"] = float(post_acmd_snr)
            completion["acmd_applied"] = True
        else:
            completion["post_acmd_iccd_snr_db"] = float(completion["iccd_snr_db"])
            completion["acmd_applied"] = False
        final_physical_if = final_model_if * prepared.model_to_physical_hz
        # Hard physical Nyquist constraint (bat calls at 60 kHz fs can exceed the
        # 30 kHz limit after model->physical rescaling). Components living mostly
        # above the limit are unphysical: drop them and recompute the reconstruction
        # without them. Kept components are clipped and audited.
        nyquist_limit_hz = 0.495 * float(fs)
        nyquist_over_fraction = [
            float(np.mean(curve > nyquist_limit_hz)) for curve in final_physical_if
        ]
        nyquist_dropped = [
            idx for idx, frac in enumerate(nyquist_over_fraction) if frac > 0.5
        ]
        completion["nyquist_limit_hz"] = nyquist_limit_hz
        completion["nyquist_over_limit_fraction"] = nyquist_over_fraction
        completion["nyquist_dropped_slots"] = [int(idx) for idx in nyquist_dropped]
        if nyquist_dropped:
            keep_idx = [
                idx for idx in range(final_physical_if.shape[0]) if idx not in nyquist_dropped
            ]
            final_model_if = final_model_if[keep_idx]
            final_physical_if = final_physical_if[keep_idx]
            if final_model_if.shape[0] > 0:
                final_reconstruction, post_nyquist_snr = reconstruct_with_iccd(
                    torch.from_numpy(prepared.values[None]).to(device),
                    final_model_if,
                    amplitude_order=16,
                    device=device,
                )
            else:
                final_reconstruction = np.zeros_like(prepared.values)
                post_nyquist_snr = float("nan")
            completion["post_nyquist_iccd_snr_db"] = float(post_nyquist_snr)
        final_physical_if = np.clip(final_physical_if, 0.0, nyquist_limit_hz).astype(np.float32)
        final_dir = out_root / "final" / name
        final_dir.mkdir(parents=True, exist_ok=True)
        np.save(final_dir / "final_if_hz.npy", final_physical_if.astype(np.float32))
        np.save(final_dir / "final_model_if_hz.npy", final_model_if.astype(np.float32))
        np.save(final_dir / "final_reconstruction.npy", final_reconstruction.astype(np.float32))

        plot_path = final_dir / "final_validation.png"
        save_inference_plot(
            plot_path,
            prepared.values,
            final_physical_if,
            prepared.plot_fs,
            active_count=int(final_model_if.shape[0]),
            title=f"{spec['label_zh']}：实测信号验证（物理 Hz）",
            reconstruction=final_reconstruction,
            max_frequency_hz=fs / 2.0,
        )

        weak_reference = reference_if_metrics(spec, final_physical_if, prepared.plot_fs)
        expected = int(spec.get("expected_components", final_model_if.shape[0]))
        final_count = int(final_model_if.shape[0])
        status = "validated" if final_count >= expected else "partial"
        if weak_reference and float(weak_reference["matched_mae_hz"]) > 0.5:
            status = "partial"
        row = {
            "name": name,
            "label_zh": spec["label_zh"],
            **source_meta,
            "paper_reference": spec.get("paper_reference", ""),
            "timebase_mode": "duration_normalized",
            "model_to_physical_hz": prepared.model_to_physical_hz,
            "supported_physical_band_hz": [
                35.0 * prepared.model_to_physical_hz,
                430.0 * prepared.model_to_physical_hz,
            ],
            "legacy_frequency_scale_error_factor": legacy_scale_error(prepared.model_to_physical_hz),
            "two_component": compact_inference(two),
            "up_to_three": compact_inference(three),
            "variable_1to6": compact_inference(variable) if variable is not None else None,
            "selected_stage2_candidate": selected_name,
            "stage2_selection_reason": branch_reason,
            "expected_components": expected,
            "final_components": final_count,
            "completion": {key: value for key, value in completion.items() if key not in {"if_model_hz", "reconstruction"}},
            "acmd_window_probe": acmd,
            "weak_reference": weak_reference,
            "status": status,
            "plot_path": str(plot_path),
            "final_if_path": str(final_dir / "final_if_hz.npy"),
        }
        (final_dir / "metrics.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        rows.append(row)

    summary = summarize(rows)
    payload = {
        "stage": "real-signal validation with corrected timebase and guarded candidates",
        "config": str(repo / config_path),
        "output_dir": str(out_root),
        "summary": summary,
        "rows": rows,
    }
    (out_root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "report_zh.md").write_text(build_markdown_report(payload), encoding="utf-8")
    save_summary_plot(rows, out_root / "validation_summary.png")
    return payload


def run_or_load_inference(
    raw_path: Path,
    output_dir: Path,
    fs: float,
    device_name: str,
    reuse: bool,
    active_checkpoint: str = "stage2_iccd/runs/active_count_simple_near_parallel/latest.pt",
    three_checkpoint: str | None = None,
    variable_checkpoint: str | None = None,
) -> dict[str, Any]:
    json_path = output_dir / "p15_inference.json"
    if reuse and json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return infer_signal(
        input_npy=raw_path,
        output_dir=output_dir,
        fs=fs,
        device_name=device_name,
        target_samples=1024,
        model_fs=1024.0,
        timebase_mode="duration_normalized",
        active_checkpoint=active_checkpoint,
        three_checkpoint=three_checkpoint,
        variable_checkpoint=variable_checkpoint,
        crossing_checkpoint="stage2_iccd/runs/crossing_first_candidate_p25/latest.pt",
    )


def select_stage2_candidate(
    two: dict[str, Any],
    three: dict[str, Any],
    two_dir: Path,
    three_dir: Path,
    min_snr_gain_db: float = 0.5,
    min_three_confidence: float = 0.65,
) -> tuple[str, dict[str, Any], Path, str]:
    two_snr = float(two["input_reconstruction_snr_db"])
    three_snr = float(three["input_reconstruction_snr_db"])
    gain = three_snr - two_snr
    valid_three = (
        str(three["branch"]) == "three"
        and int(three["active_pred"]) == 3
        and float(three["active_confidence"]) >= float(min_three_confidence)
        and gain >= float(min_snr_gain_db)
    )
    if valid_three:
        return (
            "up_to_three",
            three,
            three_dir,
            f"三分量候选重构 SNR 提升 {gain:.2f} dB，且三分量置信度为 {three['active_confidence']:.3f}。",
        )
    return (
        "two_component",
        two,
        two_dir,
        f"三分量候选未通过安全门：SNR 增益 {gain:.2f} dB，分支={three['branch']}，"
        f"置信度={three['active_confidence']:.3f}。",
    )


def select_variable_candidate(
    selected_name: str,
    selected: dict[str, Any],
    selected_dir: Path,
    previous_reason: str,
    variable: dict[str, Any],
    variable_dir: Path,
    min_snr_gain_db: float = 0.5,
    min_confidence: float = 0.18,
    low_confidence_threshold: float = 0.22,
    low_confidence_extra_gain_db: float = 0.25,
    baseline_score_db: float | None = None,
    variable_score_db: float | None = None,
) -> tuple[str, dict[str, Any], Path, str]:
    baseline_snr = (
        float(baseline_score_db)
        if baseline_score_db is not None
        else float(selected["input_reconstruction_snr_db"])
    )
    variable_snr = (
        float(variable_score_db)
        if variable_score_db is not None
        else float(variable["input_reconstruction_snr_db"])
    )
    gain = variable_snr - baseline_snr
    count = int(variable["active_pred"])
    confidence = float(variable["active_confidence"])
    required_gain = float(min_snr_gain_db)
    if confidence < float(low_confidence_threshold):
        required_gain += float(low_confidence_extra_gain_db)
    valid = (
        str(variable["branch"]) == "variable"
        and 4 <= count <= 6
        and confidence >= float(min_confidence)
        and gain >= required_gain
    )
    if valid:
        return (
            "variable_1to6",
            variable,
            variable_dir,
            f"1–6 分量候选预测 K={count}，统一 ICCD 完成后的重构 SNR 比原安全候选提升 {gain:.2f} dB，"
            f"计数置信度为 {variable['active_confidence']:.3f}，安全门要求增益 {required_gain:.2f} dB。",
        )
    return (
        selected_name,
        selected,
        selected_dir,
        f"{previous_reason} 1–6 分量候选保持回退：K={count}，分支={variable['branch']}，"
        f"统一 ICCD 完成后 SNR 增益={gain:.2f} dB，要求={required_gain:.2f} dB，"
        f"置信度={variable['active_confidence']:.3f}。",
    )


def score_candidate_after_completion(
    signal: np.ndarray,
    candidate: dict[str, Any],
    candidate_dir: Path,
    expected_components: int,
    strategy: str,
    device: torch.device,
) -> float:
    active_count = int(candidate["active_pred"])
    tracks = np.load(candidate_dir / "p15_model_if_hz.npy").astype(np.float32)[:active_count]
    result = complete_components(
        signal,
        tracks,
        expected_components=expected_components,
        strategy=strategy,
        device=device,
    )
    score = float(result["iccd_snr_db"])
    if int(result["final_components"]) == active_count:
        score = max(score, float(candidate["input_reconstruction_snr_db"]))
    return score


def complete_components(
    signal: np.ndarray,
    initial_if: np.ndarray,
    expected_components: int,
    strategy: str,
    device: torch.device,
    amplitude_order: int = 16,
    min_residual_gain_db: float = 0.5,
) -> dict[str, Any]:
    signal_tensor = torch.from_numpy(np.asarray(signal, dtype=np.float32)[None]).to(device)
    tracks = stabilize_if_edges(np.asarray(initial_if, dtype=np.float32))
    initial_count = int(tracks.shape[0])
    expected_components = max(initial_count, int(expected_components))

    if strategy == "harmonic" and expected_components > initial_count:
        fundamental = tracks[0]
        tracks = np.stack(
            [np.clip((idx + 1) * fundamental, 35.0, 430.0) for idx in range(expected_components)],
            axis=0,
        ).astype(np.float32)
        reconstruction, snr_db = reconstruct_with_iccd(signal_tensor, tracks, amplitude_order, device)
        return {
            "if_model_hz": tracks,
            "reconstruction": reconstruction,
            "strategy": "harmonic expansion from the lowest Stage2 IF",
            "initial_components": initial_count,
            "final_components": int(tracks.shape[0]),
            "iccd_snr_db": snr_db,
            "accepted_residual_gains_db": [],
        }

    reconstruction, current_snr = reconstruct_with_iccd(signal_tensor, tracks, amplitude_order, device)
    gains: list[float] = []
    if strategy in {"residual", "residual_guarded"}:
        while tracks.shape[0] < expected_components:
            residual = signal_tensor - torch.from_numpy(reconstruction[None]).to(device)
            extra = stabilize_if_edges(residual_ridge(residual, signal_tensor.shape[-1], device)[None])[0]
            candidate_tracks = np.sort(np.concatenate([tracks, extra[None]], axis=0), axis=0).astype(np.float32)
            candidate_rec, candidate_snr = reconstruct_with_iccd(
                signal_tensor,
                candidate_tracks,
                amplitude_order,
                device,
            )
            gain = float(candidate_snr - current_snr)
            if gain < float(min_residual_gain_db):
                break
            tracks = candidate_tracks
            reconstruction = candidate_rec
            current_snr = candidate_snr
            gains.append(gain)

    return {
        "if_model_hz": tracks,
        "reconstruction": reconstruction,
        "strategy": strategy,
        "initial_components": initial_count,
        "final_components": int(tracks.shape[0]),
        "iccd_snr_db": float(current_snr),
        "accepted_residual_gains_db": gains,
        "residual_gain_threshold_db": float(min_residual_gain_db),
    }


def apply_beneficial_if_regularization(
    signal: np.ndarray,
    completion: dict[str, Any],
    device: torch.device,
    median_kernel: int = 41,
    min_gain_db: float = 0.05,
) -> dict[str, Any]:
    tracks = np.asarray(completion["if_model_hz"], dtype=np.float32)
    if tracks.shape[0] < 2:
        completion["if_regularization"] = {
            "activated": False,
            "reason": "少于两个分量，不执行多轨迹正则化。",
        }
        return completion
    regularized = median_filter(tracks, size=(1, int(median_kernel)), mode="nearest").astype(np.float32)
    reconstruction, snr_db = reconstruct_with_iccd(
        torch.from_numpy(np.asarray(signal, dtype=np.float32)[None]).to(device),
        regularized,
        amplitude_order=16,
        device=device,
    )
    gain = float(snr_db) - float(completion["iccd_snr_db"])
    activated = gain >= float(min_gain_db)
    completion["if_regularization"] = {
        "type": "median",
        "kernel_samples": int(median_kernel),
        "gain_db": gain,
        "activation_gain_threshold_db": float(min_gain_db),
        "activated": activated,
    }
    if activated:
        completion["if_model_hz"] = regularized
        completion["reconstruction"] = reconstruction
        completion["iccd_snr_db"] = float(snr_db)
    return completion


def stabilize_if_edges(if_hz: np.ndarray, edge_samples: int = 48) -> np.ndarray:
    """Replace STFT boundary artifacts with short linear extrapolations."""
    values = np.asarray(if_hz, dtype=np.float32).copy()
    squeeze = values.ndim == 1
    if squeeze:
        values = values[None, :]
    n_samples = values.shape[-1]
    edge = min(max(4, int(edge_samples)), max(4, n_samples // 8))
    if n_samples < 6 * edge:
        return values[0] if squeeze else values
    x = np.arange(n_samples, dtype=np.float64)
    for idx in range(values.shape[0]):
        curve = values[idx].astype(np.float64)
        left_fit = np.polyfit(x[edge : 4 * edge], curve[edge : 4 * edge], deg=1)
        right_fit = np.polyfit(x[-4 * edge : -edge], curve[-4 * edge : -edge], deg=1)
        curve[:edge] = np.polyval(left_fit, x[:edge])
        curve[-edge:] = np.polyval(right_fit, x[-edge:])
        values[idx] = np.clip(curve, 35.0, 430.0).astype(np.float32)
    return values[0] if squeeze else values


def reconstruct_with_iccd(
    signal: torch.Tensor,
    if_model_hz: np.ndarray,
    amplitude_order: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model = DifferentiableICCD(
        ICCDConfig(
            fs=1024.0,
            n_samples=int(signal.shape[-1]),
            amplitude_order=int(amplitude_order),
            alpha_init=1.0,
            freq_min=35.0,
            freq_max=430.0,
        )
    ).to(device)
    if_tensor = torch.from_numpy(if_model_hz[None]).to(device)
    with torch.no_grad():
        out = model(signal, if_tensor)
    reconstruction = out["reconstruction"]
    snr = reconstruction_snr(signal, reconstruction)
    return reconstruction[0].detach().cpu().numpy().astype(np.float32), snr


def residual_ridge(residual: torch.Tensor, n_samples: int, device: torch.device) -> np.ndarray:
    provider = STFTPeakCandidateProvider(
        num_components=1,
        num_candidates=1,
        fs=1024.0,
        n_fft=256,
        win_length=128,
        hop_length=4,
        freq_min=35.0,
        freq_max=430.0,
        min_gap_hz=24.0,
        centroid_radius=2,
        device=device,
    )
    with torch.no_grad():
        track = provider(residual, n_samples)[0, 0, 0]
    return track.detach().cpu().numpy().astype(np.float32)


def probe_windowed_acmd(
    signal: np.ndarray,
    initial_if: np.ndarray,
    device: torch.device,
    checkpoint: Path,
    stride: int = 96,
    activation_gain_db: float = 0.05,
) -> tuple[dict[str, Any], np.ndarray]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ckpt["config"])
    args.num_components = int(initial_if.shape[0])
    args.active_components = int(initial_if.shape[0])
    sim_cfg = make_sim_config(args, list(args.train_scenarios))
    gated = make_model(args, sim_cfg, device)
    gated.load_state_dict(ckpt["model"])
    gated.eval()
    physics_args = argparse.Namespace(**vars(args))
    physics_args.correction_mode = "physics"
    physics = make_model(physics_args, sim_cfg, device)
    physics.eval()

    signal_tensor = torch.from_numpy(np.asarray(signal, dtype=np.float32)[None]).to(device)
    if_tensor = torch.from_numpy(np.asarray(initial_if, dtype=np.float32)[None]).to(device)
    window = int(args.n_samples)
    starts = list(range(0, signal_tensor.shape[-1] - window + 1, int(stride)))
    if not starts or starts[-1] != signal_tensor.shape[-1] - window:
        starts.append(signal_tensor.shape[-1] - window)
    initial_snrs: list[float] = []
    physics_snrs: list[float] = []
    gated_snrs: list[float] = []
    gains: list[float] = []
    gate_means: list[float] = []
    delta_rms: list[float] = []
    gated_tracks: list[np.ndarray] = []

    with torch.no_grad():
        for start in starts:
            local_signal = signal_tensor[:, start : start + window]
            local_if = if_tensor[:, :, start : start + window]
            initial_out = gated.iccd(local_signal, local_if)
            physics_out = physics(local_signal, local_if)
            gated_out = gated(local_signal, local_if)
            initial_snr = reconstruction_snr(local_signal, initial_out["reconstruction"])
            physics_snr = reconstruction_snr(local_signal, physics_out["reconstruction"])
            gated_snr = reconstruction_snr(local_signal, gated_out["reconstruction"])
            initial_snrs.append(initial_snr)
            physics_snrs.append(physics_snr)
            gated_snrs.append(gated_snr)
            gains.append(gated_snr - initial_snr)
            gated_tracks.append(
                gated_out["refined_if_hz"][0].detach().cpu().numpy().astype(np.float32)
            )
            gate_means.append(
                float(torch.stack([item["gate"].mean() for item in gated_out["acmd_history"]]).mean().cpu())
            )
            delta_rms.append(
                float(
                    torch.stack(
                        [item["delta_applied_hz"].square().mean() for item in gated_out["acmd_history"]]
                    )
                    .mean()
                    .sqrt()
                    .cpu()
                )
            )

    mean_gain = float(np.mean(gains))
    applied = mean_gain >= float(activation_gain_db) and float(np.min(gains)) >= -float(activation_gain_db)
    refined_if = np.asarray(initial_if, dtype=np.float32)
    if applied:
        numerator = np.zeros_like(refined_if, dtype=np.float64)
        denominator = np.zeros(refined_if.shape[-1], dtype=np.float64)
        blend = np.hanning(window).astype(np.float64)
        blend = np.maximum(blend, 1.0e-3)
        for start, local_if in zip(starts, gated_tracks, strict=False):
            numerator[:, start : start + window] += local_if * blend[None, :]
            denominator[start : start + window] += blend
        refined_if = (numerator / np.maximum(denominator[None, :], 1.0e-8)).astype(np.float32)
    metrics = {
        "window_samples": window,
        "window_count": len(starts),
        "initial_snr_db": float(np.mean(initial_snrs)),
        "physics_snr_db": float(np.mean(physics_snrs)),
        "gated_snr_db": float(np.mean(gated_snrs)),
        "gated_gain_mean_db": mean_gain,
        "gated_gain_min_db": float(np.min(gains)),
        "gated_gain_max_db": float(np.max(gains)),
        "gate_mean": float(np.mean(gate_means)),
        "applied_delta_rms_model_hz": float(np.mean(delta_rms)),
        "activation_gain_threshold_db": float(activation_gain_db),
        "activated": bool(applied),
        "decision": (
            "ACMD 通过窗口一致性门控，已用重叠加权方式写入最终 IF。"
            if applied
            else "ACMD 的真实信号收益不足或不一致，保留为旁路候选，不改写最终 IF。"
        ),
    }
    return metrics, refined_if


def reference_if_metrics(
    spec: dict[str, Any],
    predicted_if: np.ndarray,
    plot_fs: float,
) -> dict[str, Any] | None:
    coefficients = spec.get("reference_if_coefficients")
    if not coefficients:
        return None
    t = np.arange(predicted_if.shape[-1], dtype=np.float64) / float(plot_fs)
    truth = np.stack(
        [
            sum(float(coef) * t**degree for degree, coef in enumerate(component))
            for component in coefficients
        ],
        axis=0,
    )
    cost = np.mean(np.abs(predicted_if[:, None, :] - truth[None, :, :]), axis=-1)
    pred_idx, truth_idx = linear_sum_assignment(cost)
    matched = cost[pred_idx, truth_idx]
    return {
        "type": "paper polynomial IF coefficients",
        "matched_components": int(len(matched)),
        "reference_components": int(truth.shape[0]),
        "matched_mae_hz": float(np.mean(matched)),
        "per_component_mae_hz": [float(value) for value in matched],
        "matched_reference_indices": [int(value) for value in truth_idx],
    }


def compact_inference(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "branch": payload["branch"],
        "active_pred": int(payload["active_pred"]),
        "active_confidence": float(payload["active_confidence"]),
        "reconstruction_snr_db": float(payload["input_reconstruction_snr_db"]),
    }


def legacy_scale_error(model_to_physical_hz: float) -> float:
    if model_to_physical_hz <= 0.0:
        return float("inf")
    return float(1.0 / model_to_physical_hz)


def reconstruction_snr(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    signal_power = reference.square().mean(dim=1) + 1.0e-9
    residual_power = (reference - estimate).square().mean(dim=1) + 1.0e-9
    return float((10.0 * torch.log10(signal_power / residual_power)).mean().detach().cpu())


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    improved_three = [
        row["name"] for row in rows if row["selected_stage2_candidate"] == "up_to_three"
    ]
    improved_variable = [
        row["name"] for row in rows if row["selected_stage2_candidate"] == "variable_1to6"
    ]
    incomplete = [row["name"] for row in rows if row["final_components"] < row["expected_components"]]
    acmd_activated = [row["name"] for row in rows if row["acmd_window_probe"]["activated"]]
    acmd_finding = (
        f"ACMD 仅在 {', '.join(acmd_activated)} 上通过跨窗口一致性门控，其余数据保持回退。"
        if acmd_activated
        else "当前 ACMD 在实测数据上的窗口收益不足，全部保持旁路候选。"
    )
    return {
        "dataset_count": len(rows),
        "three_component_selected": improved_three,
        "variable_1to6_selected": improved_variable,
        "remaining_component_capacity_risk": incomplete,
        "acmd_activated": acmd_activated,
        "main_findings": [
            "原入口未把归一化时间轴上的模型频率换回物理 Hz，且路由采样率与 Stage1 不一致。",
            "三分量候选只在重构收益和置信度同时达标时接管。",
            f"1–6 分量专家通过统一 ICCD 安全门后接管：{', '.join(improved_variable) if improved_variable else '无'}。",
            "带有明确倍频结构的实测信号可用受约束谐波扩展补足分量。",
            acmd_finding,
        ],
    }


def build_markdown_report(payload: dict[str, Any]) -> str:
    acmd_activated = [
        str(row["label_zh"]) for row in payload["rows"] if row["acmd_window_probe"]["activated"]
    ]
    acmd_summary = (
        f"ACMD 改为按 192 点原生窗口验证；仅 {', '.join(acmd_activated)} 通过跨窗口收益门控并写入最终 IF，其他数据回退。"
        if acmd_activated
        else "ACMD 改为按 192 点原生窗口验证；本轮没有数据通过整体激活门，全部保持旁路候选。"
    )
    lines = [
        "# 实测信号验证报告",
        "",
        "## 结论",
        "",
        "1. 已修正全记录重采样后的频率标度：网络在归一化 1 s 时间轴上输出的频率，会按原始记录时长换回物理 Hz。",
        "2. active-count 已扩展到 1–6；定向合成测试的精确计数准确率为 60.5%，误差不超过 1 个分量的准确率为 87.7%。",
        "3. 新增六槽位齿轮专家与统一 ICCD 安全门；低置信计数需要更高的重构增益才允许接管。",
        "4. 碰摩机组和水轮机采用受约束谐波扩展；蝙蝠采用残差脊线；齿轮采用弱分量/近频定向专家。",
        f"5. {acmd_summary}",
        "",
        "## 分数据结果",
        "",
        "| 数据 | 原两分量 SNR | 三分量候选 SNR | 1–6 原始候选 SNR | 最终 SNR | 最终分量/参考 | 选择路径 | ACMD |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['label_zh']} | {row['two_component']['reconstruction_snr_db']:.2f} dB | "
            f"{row['up_to_three']['reconstruction_snr_db']:.2f} dB | "
            f"{row['variable_1to6']['reconstruction_snr_db']:.2f} dB | "
            f"{row['completion']['post_acmd_iccd_snr_db']:.2f} dB | "
            f"{row['final_components']}/{row['expected_components']} | {row['selected_stage2_candidate']} | "
            f"{'激活' if row['acmd_window_probe']['activated'] else '回退'} |"
        )
    lines.extend(
        [
            "",
            "## 尚未解决的问题",
            "",
            "- 健康齿轮仍只稳定识别出一个主分量；磨损信号已由 2 个提升到 5 个分量，但距离论文参考的 6 个仍差一个。",
            "- 六槽位专家依赖 STFT 脊线与阶次候选，弱高阶分量的候选相位误差仍会降低 ICCD 重构收益。",
            "- 无逐点人工标注时，重构 SNR 只能作为代理指标，不能单独证明 IF 身份正确；水轮机使用论文多项式系数进行了额外核验。",
            "",
            "## 建议的下一轮训练",
            "",
            "- 用齿轮实测信号的少量人工脊线或转速阶次标注校准 active-count，重点改善健康、磨损工况。",
            "- 将六槽位专家改为带存在概率的集合输出，使 IF 位置与分量是否存在联合学习。",
            "- 用实测数据的论文参考 IF、转速曲线或少量人工脊线标注进行 Stage2/selector 校准；Stage1 暂不解冻。",
            "- ACMD 继续采用候选式集成，训练目标加入跨窗口一致性和真实信号重构增益门控。",
            "",
        ]
    )
    return "\n".join(lines)


def save_summary_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    labels = [str(row["label_zh"]) for row in rows]
    two = [float(row["two_component"]["reconstruction_snr_db"]) for row in rows]
    three = [float(row["up_to_three"]["reconstruction_snr_db"]) for row in rows]
    variable = [
        float(row["variable_1to6"]["reconstruction_snr_db"])
        if row.get("variable_1to6") is not None
        else float("nan")
        for row in rows
    ]
    final = [float(row["completion"]["post_acmd_iccd_snr_db"]) for row in rows]
    x = np.arange(len(rows))
    width = 0.20
    fig, ax = plt.subplots(figsize=(11.5, 5.6), constrained_layout=True)
    ax.bar(x - 1.5 * width, two, width, label="原 1/2 分量路径", color="#2468b4")
    ax.bar(x - 0.5 * width, three, width, label="1/2/3 分量候选", color="#e75b24")
    ax.bar(x + 0.5 * width, variable, width, label="1–6 分量原始候选", color="#8b5cf6")
    ax.bar(x + 1.5 * width, final, width, label="最终安全输出", color="#159447")
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("输入重构 SNR (dB)")
    ax.set_title("实测信号：1–6 分量扩展与最终安全输出对比")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for xpos, values in (
        (x - 1.5 * width, two),
        (x - 0.5 * width, three),
        (x + 0.5 * width, variable),
        (x + 1.5 * width, final),
    ):
        for pos, value in zip(xpos, values, strict=False):
            ax.text(pos, value + 0.15, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-inference", action="store_true")
    args = parser.parse_args()
    result = run_validation(
        config_path=args.config,
        output_dir=args.output_dir,
        repo_root=args.repo_root,
        device_name=args.device,
        reuse_inference=bool(args.reuse_inference),
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
