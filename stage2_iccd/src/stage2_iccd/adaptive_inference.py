from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, find_peaks, sosfiltfilt, stft

from ifnet_stage1.config import choose_device

from .infer_p15_signal import prepare_signal_with_timebase
from .pipeline import P15PipelineConfig, P15Stage2Pipeline


_SIMHEI = Path("C:/Windows/Fonts/simhei.ttf")
if _SIMHEI.exists():
    font_manager.fontManager.addfont(_SIMHEI)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class AdaptiveEntryConfig:
    """Frequency-cycle-aware front end for a 35–430 cycles/record network."""

    target_samples: int = 1024
    model_fs: float = 1024.0
    min_model_cycles: float = 35.0
    max_model_cycles: float = 430.0
    preferred_min_cycles: float = 48.0
    preferred_max_cycles: float = 360.0
    overlap_fraction: float = 0.55
    max_bands: int = 3
    max_windows_per_band: int = 10
    min_source_window_samples: int = 256
    peak_prominence_db: float = 4.0
    peak_floor_db: float = 6.0
    max_spectral_peaks: int = 18
    band_ratio_limit: float = 7.5
    band_margin_fraction: float = 0.14
    match_cost_threshold: float = 1.15
    min_persistence: float = 0.28
    min_spectral_support: float = 0.12
    min_residual_gain_db: float = 0.05
    event_residual_gain_db: float = 0.30
    event_spectral_support: float = 0.22
    duplicate_cost_threshold: float = 0.55
    duplicate_component_correlation: float = 0.45
    min_global_residual_gain_db: float = 0.05
    min_energy_persistence: float = 0.08
    max_output_components: int = 6


@dataclass
class WindowPlan:
    band_index: int
    low_hz: float
    high_hz: float
    window_s: float
    window_samples: int
    starts: list[int]
    source: str = "TFR peak clustering"


@dataclass
class LocalCandidate:
    candidate_id: int
    band_index: int
    window_index: int
    component_index: int
    start: int
    end: int
    fs: float
    time_s: np.ndarray
    if_hz: np.ndarray
    component: np.ndarray
    spectral_support: float
    residual_gain_db: float
    component_energy_ratio: float
    count_confidence: float


@dataclass
class GlobalTrack:
    track_id: int
    segments: list[LocalCandidate] = field(default_factory=list)
    accepted: bool = False
    score: float = 0.0
    persistence: float = 0.0
    spectral_support: float = 0.0
    residual_gain_db: float = 0.0
    component_energy_ratio: float = 0.0
    count_confidence: float = 0.0
    rejection_reason: str = ""


def plan_frequency_cycle_windows(
    signal: np.ndarray,
    fs: float,
    cfg: AdaptiveEntryConfig | None = None,
) -> tuple[list[WindowPlan], dict[str, Any]]:
    cfg = cfg or AdaptiveEntryConfig()
    values = np.asarray(signal, dtype=np.float64).reshape(-1)
    if values.size < cfg.min_source_window_samples:
        raise ValueError("Signal is too short for adaptive window planning.")
    duration = values.size / float(fs)
    frequencies, score_db, peaks = _robust_tfr_peaks(values, fs, cfg)
    concurrent_count = estimate_concurrent_tfr_count(values, fs, cfg.max_output_components)
    peak_freqs = frequencies[peaks]
    peak_scores = score_db[peaks]
    if peak_freqs.size == 0:
        peak_freqs = _spectral_quantile_fallback(frequencies, score_db)
        peak_scores = np.interp(peak_freqs, frequencies, score_db)

    order = np.argsort(peak_freqs)
    peak_freqs = peak_freqs[order]
    peak_scores = peak_scores[order]
    clusters = _cluster_spectral_peaks(peak_freqs, peak_scores, cfg)
    plans: list[WindowPlan] = []
    for band_index, cluster in enumerate(clusters[: cfg.max_bands]):
        low_peak = max(float(np.min(cluster)), fs / max(values.size, 2))
        high_peak = min(float(np.max(cluster)), 0.495 * fs)
        if high_peak <= low_peak:
            high_peak = min(0.495 * fs, low_peak * 1.25 + fs / values.size)
        span = max(high_peak - low_peak, fs / values.size)
        margin = min(
            0.35 * low_peak,
            max(fs / values.size, cfg.band_margin_fraction * span),
        )
        low_hz = max(fs / values.size, low_peak - margin)
        high_hz = min(0.495 * fs, high_peak + margin)
        min_duration = cfg.preferred_min_cycles / max(low_peak, 1.0e-6)
        max_duration = cfg.preferred_max_cycles / max(high_peak, 1.0e-6)
        if min_duration <= max_duration:
            window_s = float(np.sqrt(min_duration * max_duration))
        else:
            # The band is wider than the model cycle ratio. Bias toward the
            # high-frequency limit and let the filter-bank split carry the rest.
            window_s = float(max_duration)
        minimum_from_samples = cfg.min_source_window_samples / float(fs)
        window_s = float(np.clip(window_s, minimum_from_samples, duration))
        window_samples = min(values.size, max(cfg.min_source_window_samples, int(round(window_s * fs))))
        window_s = window_samples / float(fs)
        starts = _window_starts(
            values.size,
            window_samples,
            cfg.overlap_fraction,
            cfg.max_windows_per_band,
        )
        plans.append(
            WindowPlan(
                band_index=band_index,
                low_hz=low_hz,
                high_hz=high_hz,
                window_s=window_s,
                window_samples=window_samples,
                starts=starts,
            )
        )
    diagnostics = {
        "duration_s": duration,
        "frequency_resolution_hz": float(frequencies[1] - frequencies[0]) if frequencies.size > 1 else fs,
        "detected_peak_hz": [float(value) for value in peak_freqs],
        "detected_peak_score_db": [float(value) for value in peak_scores],
        "concurrent_tfr_count": concurrent_count,
        "plans": [asdict(plan) for plan in plans],
    }
    return plans, diagnostics


class AdaptiveStage2Inference:
    """Run fixed Stage2 checkpoints through adaptive bands/windows and fuse tracks."""

    def __init__(
        self,
        pipeline_cfg: P15PipelineConfig,
        entry_cfg: AdaptiveEntryConfig | None = None,
        device_name: str = "auto",
    ):
        self.entry_cfg = entry_cfg or AdaptiveEntryConfig()
        self.device = choose_device(device_name)
        self.pipeline = P15Stage2Pipeline(pipeline_cfg, device=self.device)

    @torch.no_grad()
    def infer(
        self,
        signal: np.ndarray,
        fs: float,
        output_dir: str | Path | None = None,
        label: str = "实测信号",
    ) -> dict[str, Any]:
        values = np.asarray(signal, dtype=np.float32).reshape(-1)
        plans, plan_diagnostics = plan_frequency_cycle_windows(values, fs, self.entry_cfg)
        whole_prepared = prepare_signal_with_timebase(
            values,
            source_fs=fs,
            target_samples=self.entry_cfg.target_samples,
            model_fs=self.entry_cfg.model_fs,
            timebase_mode="duration_normalized",
        )
        whole_tensor = torch.from_numpy(whole_prepared.values[None]).to(self.device)
        whole_dummy_if = torch.zeros((1, 2, whole_prepared.model_samples), device=self.device)
        whole_batch = {
            "signal": whole_tensor,
            "if_hz": whole_dummy_if,
            "clean": whole_tensor,
            "components": torch.zeros_like(whole_dummy_if),
            "active_mask": torch.ones((1, 2), device=self.device),
            "scenario": ["unknown"],
        }
        whole_out, whole_route = self.pipeline.run(
            whole_batch,
            whole_prepared.model_fs,
            scenario_hints=None,
        )
        whole_count = int(whole_route["active_pred"][0].detach().cpu())
        whole_confidence = float(whole_route["active_confidence"][0].detach().cpu())
        whole_if_model = whole_out["identity_stable_if_hz"][0, :whole_count].detach().cpu().numpy()
        whole_if_hz = np.stack(
            [
                _resample_1d(curve, values.size) * whole_prepared.model_to_physical_hz
                for curve in whole_if_model
            ],
            axis=0,
        ) if whole_count > 0 else np.zeros((0, values.size), dtype=np.float32)
        if whole_if_hz.size:
            whole_if_hz = np.clip(whole_if_hz, 0.0, 0.495 * float(fs)).astype(np.float32)
        whole_scale = max(float(np.std(values)), 1.0e-6)
        whole_component_model = (
            whole_out["components"][0, :whole_count].detach().cpu().numpy()
            if whole_count > 0
            else np.zeros((0, whole_prepared.model_samples), dtype=np.float32)
        )
        whole_components = (
            np.stack(
                [_resample_1d(component, values.size) * whole_scale for component in whole_component_model],
                axis=0,
            )
            if whole_count > 0
            else np.zeros((0, values.size), dtype=np.float32)
        )
        whole_reconstruction = np.sum(whole_components, axis=0).astype(np.float32)
        local_candidates: list[LocalCandidate] = []
        window_rows: list[dict[str, Any]] = []
        candidate_id = 0
        window_index = 0
        for plan in plans:
            band_signal = _filter_band(values, fs, plan.low_hz, plan.high_hz)
            for start in plan.starts:
                end = start + plan.window_samples
                local_raw = band_signal[start:end].astype(np.float32)
                prepared = prepare_signal_with_timebase(
                    local_raw,
                    source_fs=fs,
                    target_samples=self.entry_cfg.target_samples,
                    model_fs=self.entry_cfg.model_fs,
                    timebase_mode="duration_normalized",
                )
                tensor = torch.from_numpy(prepared.values[None]).to(self.device)
                dummy_if = torch.zeros((1, 2, prepared.model_samples), device=self.device)
                batch = {
                    "signal": tensor,
                    "if_hz": dummy_if,
                    "clean": tensor,
                    "components": torch.zeros_like(dummy_if),
                    "active_mask": torch.ones((1, 2), device=self.device),
                    "scenario": ["unknown"],
                }
                out, route = self.pipeline.run(batch, prepared.model_fs, scenario_hints=None)
                active_count = int(route["active_pred"][0].detach().cpu())
                rejected = active_count <= 0
                count_confidence = float(route["active_confidence"][0].detach().cpu())
                if rejected:
                    active_count = 0
                if_model = out["identity_stable_if_hz"][0].detach().cpu().numpy()
                components = out["components"][0].detach().cpu().numpy()
                active_count = min(active_count, if_model.shape[0], components.shape[0])
                if_hz = if_model[:active_count] * prepared.model_to_physical_hz
                components = components[:active_count]
                # Hard physical Nyquist constraint: candidates living mostly above the
                # physical limit are unphysical and dropped; minor edge excursions are
                # clipped. Must happen BEFORE spectral support is measured, otherwise
                # out-of-range ridges are silently adsorbed onto the edge STFT bin.
                nyquist_limit_hz = 0.495 * float(fs)
                if active_count:
                    over_fraction = [float(np.mean(curve > nyquist_limit_hz)) for curve in if_hz]
                    keep_idx = [idx for idx, frac in enumerate(over_fraction) if frac <= 0.5]
                    dropped_nyquist = [idx for idx, frac in enumerate(over_fraction) if frac > 0.5]
                    if dropped_nyquist:
                        if_hz = if_hz[keep_idx]
                        components = components[keep_idx]
                        active_count = len(keep_idx)
                    if_hz = np.clip(if_hz, 0.0, nyquist_limit_hz).astype(np.float32)
                else:
                    over_fraction = []
                    dropped_nyquist = []
                source_components = np.stack(
                    [_resample_1d(component, plan.window_samples) for component in components],
                    axis=0,
                ) if active_count else np.zeros((0, plan.window_samples), dtype=np.float32)
                local_scale = max(float(np.std(local_raw)), 1.0e-6)
                source_components *= local_scale
                gains = _leave_one_component_out_gains(prepared.values, components)
                supports = [
                    _ridge_spectral_support(local_raw, fs, if_hz[idx])
                    for idx in range(active_count)
                ]
                signal_power = float(np.mean(np.square(local_raw - np.mean(local_raw)))) + 1.0e-9
                energy_ratios = [
                    float(np.mean(np.square(source_components[idx])) / signal_power)
                    for idx in range(active_count)
                ]
                t_local = np.arange(self.entry_cfg.target_samples, dtype=np.float64)
                t_local = start / fs + t_local / (self.entry_cfg.target_samples - 1) * (plan.window_samples - 1) / fs
                for component_index in range(active_count):
                    local_candidates.append(
                        LocalCandidate(
                            candidate_id=candidate_id,
                            band_index=plan.band_index,
                            window_index=window_index,
                            component_index=component_index,
                            start=start,
                            end=end,
                            fs=float(fs),
                            time_s=t_local.copy(),
                            if_hz=if_hz[component_index].astype(np.float32),
                            component=source_components[component_index].astype(np.float32),
                            spectral_support=float(supports[component_index]),
                            residual_gain_db=float(gains[component_index]),
                            component_energy_ratio=float(energy_ratios[component_index]),
                            count_confidence=count_confidence,
                        )
                    )
                    candidate_id += 1
                window_rows.append(
                    {
                        "window_index": window_index,
                        "band_index": plan.band_index,
                        "start_s": float(start / fs),
                        "end_s": float(end / fs),
                        "window_s": plan.window_s,
                        "band_hz": [plan.low_hz, plan.high_hz],
                        "active_pred": int(active_count),
                        "active_confidence": count_confidence,
                        "rejected": rejected,
                        "branch": route["branch"][0],
                        "nyquist_limit_hz": nyquist_limit_hz,
                        "nyquist_over_limit_fraction": [float(value) for value in over_fraction],
                        "nyquist_dropped_slots": [int(value) for value in dropped_nyquist],
                        "spectral_support": [float(value) for value in supports],
                        "residual_gain_db": [float(value) for value in gains],
                    }
                )
                window_index += 1

        tracks = fuse_and_prune_tracks(
            local_candidates,
            n_samples=values.size,
            fs=fs,
            cfg=self.entry_cfg,
        )
        tracks = apply_global_residual_pruning(
            tracks,
            reference=values - float(np.mean(values)),
            n_samples=values.size,
            fs=fs,
            cfg=self.entry_cfg,
        )
        tracks = apply_energy_persistence_pruning(
            tracks,
            self.entry_cfg,
            duration_s=values.size / float(fs),
        )
        local_counts = [int(row["active_pred"]) for row in window_rows if int(row["active_pred"]) > 0]
        local_median = int(np.rint(np.median(local_counts))) if local_counts else 1
        count_cap, count_reason = combine_count_evidence(
            whole_count=whole_count,
            whole_confidence=whole_confidence,
            local_median=local_median,
            tfr_count=plan_diagnostics["concurrent_tfr_count"],
            max_components=self.entry_cfg.max_output_components,
        )
        tracks = apply_concurrent_count_cap(
            tracks,
            count_cap,
        )
        accepted = [track for track in tracks if track.accepted]
        accepted.sort(key=lambda item: item.score, reverse=True)
        accepted = accepted[: self.entry_cfg.max_output_components]
        if_tracks, reconstruction = stitch_tracks_and_reconstruction(
            accepted,
            n_samples=values.size,
            fs=fs,
        )
        reference = values - float(np.mean(values))
        reconstruction_snr = _snr_db(reference, reconstruction)
        whole_selected = select_whole_component_subset(
            reference,
            whole_components,
            max_count=count_cap,
            min_gain_db=self.entry_cfg.min_global_residual_gain_db,
        )
        if whole_selected:
            whole_pruned_if = whole_if_hz[whole_selected].astype(np.float32)
            whole_pruned_reconstruction = np.sum(
                whole_components[whole_selected],
                axis=0,
            ).astype(np.float32)
        else:
            whole_pruned_if = np.zeros((0, values.size), dtype=np.float32)
            whole_pruned_reconstruction = np.zeros(values.size, dtype=np.float32)
        whole_snr = _snr_db(reference, whole_pruned_reconstruction)
        selected_mode = "adaptive_windows"
        if reconstruction_snr < whole_snr + 0.05:
            if_tracks = whole_pruned_if
            reconstruction = whole_pruned_reconstruction
            reconstruction_snr = whole_snr
            selected_mode = "whole_record_safety_fallback"
        payload = {
            "entry_config": asdict(self.entry_cfg),
            "plan": plan_diagnostics,
            "window_count": len(window_rows),
            "count_consensus": {
                "whole_record_count": whole_count,
                "whole_record_confidence": whole_confidence,
                "local_window_median_count": local_median,
                "tfr_count": plan_diagnostics["concurrent_tfr_count"],
                "recommended_count_cap": count_cap,
                "decision": count_reason,
            },
            "window_rows": window_rows,
            "local_candidate_count": len(local_candidates),
            "fused_track_count": len(tracks),
            "active_pred": len(accepted),
            "selected_output_mode": selected_mode,
            "whole_record_candidate": {
                "active_pred": len(whole_selected),
                "raw_active_pred": whole_count,
                "active_confidence": whole_confidence,
                "reconstruction_snr_db": whole_snr,
            },
            "accepted_track_ids": [track.track_id for track in accepted],
            "tracks": [_track_to_json(track) for track in tracks],
            "reconstruction_snr_db": reconstruction_snr,
            "if_hz": if_tracks,
            "reconstruction": reconstruction,
        }
        if selected_mode == "whole_record_safety_fallback":
            payload["active_pred"] = len(whole_selected)
        if output_dir is not None:
            self._save_outputs(Path(output_dir), payload, values, fs, label)
        return payload

    @staticmethod
    def _save_outputs(
        output_dir: Path,
        payload: dict[str, Any],
        signal: np.ndarray,
        fs: float,
        label: str,
    ) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / "adaptive_if_hz.npy", payload["if_hz"].astype(np.float32))
        np.save(output_dir / "adaptive_reconstruction.npy", payload["reconstruction"].astype(np.float32))
        serializable = {key: value for key, value in payload.items() if key not in {"if_hz", "reconstruction"}}
        (output_dir / "adaptive_metrics.json").write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        save_adaptive_plot(
            output_dir / "adaptive_result.png",
            signal,
            fs,
            payload["if_hz"],
            payload["reconstruction"],
            label,
            payload["reconstruction_snr_db"],
        )


def fuse_and_prune_tracks(
    candidates: list[LocalCandidate],
    n_samples: int,
    fs: float,
    cfg: AdaptiveEntryConfig,
) -> list[GlobalTrack]:
    tracks: list[GlobalTrack] = []
    grouped: dict[int, list[LocalCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.window_index, []).append(candidate)
    for window_index in sorted(grouped):
        local = grouped[window_index]
        if not tracks:
            tracks.extend(
                GlobalTrack(track_id=idx, segments=[candidate])
                for idx, candidate in enumerate(local)
            )
            continue
        cost = np.full((len(tracks), len(local)), 1.0e6, dtype=np.float64)
        for row, track in enumerate(tracks):
            for col, candidate in enumerate(local):
                value = _track_candidate_cost(track, candidate)
                if np.isfinite(value):
                    cost[row, col] = value
        assigned_local: set[int] = set()
        assigned_tracks: set[int] = set()
        if cost.size:
            row_idx, col_idx = linear_sum_assignment(cost)
            for row, col in zip(row_idx, col_idx, strict=True):
                if cost[row, col] <= cfg.match_cost_threshold:
                    tracks[row].segments.append(local[col])
                    assigned_local.add(col)
                    assigned_tracks.add(row)
        for col, candidate in enumerate(local):
            if col not in assigned_local:
                tracks.append(GlobalTrack(track_id=len(tracks), segments=[candidate]))

    tracks = _merge_duplicate_tracks(tracks, cfg)
    total_duration = n_samples / float(fs)
    for track in tracks:
        intervals = [(segment.start / fs, segment.end / fs) for segment in track.segments]
        track.persistence = _union_duration(intervals) / max(total_duration, 1.0e-9)
        weights = np.asarray(
            [max(segment.component_energy_ratio, 1.0e-4) for segment in track.segments],
            dtype=np.float64,
        )
        weights /= np.sum(weights)
        track.spectral_support = float(
            np.sum(weights * np.asarray([segment.spectral_support for segment in track.segments]))
        )
        track.residual_gain_db = float(
            np.sum(weights * np.asarray([segment.residual_gain_db for segment in track.segments]))
        )
        track.component_energy_ratio = float(
            np.sum(weights * np.asarray([segment.component_energy_ratio for segment in track.segments]))
        )
        track.count_confidence = float(
            np.mean([segment.count_confidence for segment in track.segments])
        )
        residual_score = 1.0 / (1.0 + np.exp(-4.0 * (track.residual_gain_db - 0.10)))
        energy_score = min(1.0, track.component_energy_ratio / 0.25)
        track.score = float(
            0.30 * min(1.0, track.persistence / 0.60)
            + 0.30 * min(1.0, track.spectral_support / 0.45)
            + 0.25 * residual_score
            + 0.10 * energy_score
            + 0.05 * track.count_confidence
        )
        persistent = (
            track.persistence >= cfg.min_persistence
            and track.spectral_support >= cfg.min_spectral_support
            and track.residual_gain_db >= cfg.min_residual_gain_db
        )
        event = (
            track.persistence >= 0.18
            and len({segment.window_index for segment in track.segments}) >= 2
            and
            track.residual_gain_db >= cfg.event_residual_gain_db
            and track.spectral_support >= cfg.event_spectral_support
        )
        track.accepted = bool(persistent or event)
        if not track.accepted:
            reasons = []
            if track.persistence < cfg.min_persistence:
                reasons.append("跨窗持续性不足")
            if track.spectral_support < cfg.min_spectral_support:
                reasons.append("脊线谱能量不足")
            if track.residual_gain_db < cfg.min_residual_gain_db:
                reasons.append("残差收益不足")
            track.rejection_reason = "、".join(reasons)
    accepted = sorted((item for item in tracks if item.accepted), key=lambda item: item.score, reverse=True)
    for track in accepted[cfg.max_output_components :]:
        track.accepted = False
        track.rejection_reason = "超过最大输出分量数，按联合得分裁剪"
    return tracks


def stitch_tracks_and_reconstruction(
    tracks: list[GlobalTrack],
    n_samples: int,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not tracks:
        return np.zeros((0, n_samples), dtype=np.float32), np.zeros(n_samples, dtype=np.float32)
    if_rows = []
    component_rows = []
    for track in tracks:
        if_num = np.zeros(n_samples, dtype=np.float64)
        comp_num = np.zeros(n_samples, dtype=np.float64)
        denom = np.zeros(n_samples, dtype=np.float64)
        for segment in track.segments:
            length = segment.end - segment.start
            window = np.maximum(np.hanning(length), 1.0e-3)
            source_time = np.arange(segment.start, segment.end, dtype=np.float64) / fs
            curve = np.interp(source_time, segment.time_s, segment.if_hz)
            if_num[segment.start : segment.end] += curve * window
            comp_num[segment.start : segment.end] += segment.component * window
            denom[segment.start : segment.end] += window
        valid = denom > 0
        curve = np.full(n_samples, np.nan, dtype=np.float64)
        component = np.zeros(n_samples, dtype=np.float64)
        curve[valid] = if_num[valid] / denom[valid]
        component[valid] = comp_num[valid] / denom[valid]
        valid_idx = np.flatnonzero(valid)
        if valid_idx.size:
            curve[: valid_idx[0]] = curve[valid_idx[0]]
            curve[valid_idx[-1] + 1 :] = curve[valid_idx[-1]]
            missing = np.isnan(curve)
            curve[missing] = np.interp(np.flatnonzero(missing), valid_idx, curve[valid_idx])
        else:
            curve[:] = 0.0
        if_rows.append(curve.astype(np.float32))
        component_rows.append(component.astype(np.float32))
    components = np.stack(component_rows, axis=0)
    return np.stack(if_rows, axis=0), np.sum(components, axis=0).astype(np.float32)


def apply_global_residual_pruning(
    tracks: list[GlobalTrack],
    reference: np.ndarray,
    n_samples: int,
    fs: float,
    cfg: AdaptiveEntryConfig,
) -> list[GlobalTrack]:
    """Greedily retain only tracks that improve the full-record residual."""

    eligible = [track for track in tracks if track.accepted]
    if not eligible:
        return tracks
    component_rows = []
    for track in eligible:
        _, component = stitch_tracks_and_reconstruction([track], n_samples, fs)
        component_rows.append(component)
    current = np.zeros(n_samples, dtype=np.float32)
    current_snr = _snr_db(reference, current)
    remaining = set(range(len(eligible)))
    selected: list[int] = []
    gains: dict[int, float] = {}
    while remaining and len(selected) < cfg.max_output_components:
        best_idx = -1
        best_gain = -float("inf")
        best_snr = current_snr
        for idx in remaining:
            candidate_snr = _snr_db(reference, current + component_rows[idx])
            gain = candidate_snr - current_snr
            if gain > best_gain:
                best_idx = idx
                best_gain = gain
                best_snr = candidate_snr
        if best_idx < 0 or best_gain < cfg.min_global_residual_gain_db:
            break
        selected.append(best_idx)
        gains[best_idx] = float(best_gain)
        current = current + component_rows[best_idx]
        current_snr = best_snr
        remaining.remove(best_idx)
    selected_set = set(selected)
    for idx, track in enumerate(eligible):
        if idx in selected_set:
            track.score += 0.08 * min(1.0, gains[idx] / 1.0)
            continue
        track.accepted = False
        track.rejection_reason = (
            f"全记录残差收益不足（贪心接纳门限 {cfg.min_global_residual_gain_db:.2f} dB）"
        )
    return tracks


def apply_energy_persistence_pruning(
    tracks: list[GlobalTrack],
    cfg: AdaptiveEntryConfig,
    duration_s: float,
) -> list[GlobalTrack]:
    """Reject weak fragments whose energy is not sustained across the record."""

    threshold = cfg.min_energy_persistence
    if duration_s >= 10.0:
        # Long machinery records dilute the global energy of weak harmonics;
        # persistence and the later count cap remain the dominant safeguards.
        threshold = min(threshold, 0.015)
    for track in tracks:
        if not track.accepted:
            continue
        coverage = min(1.0, track.persistence / 0.80)
        joint_support = track.component_energy_ratio * coverage
        localized_strong_event = (
            track.persistence >= 0.18
            and track.component_energy_ratio >= 0.20
            and track.spectral_support >= 0.80
            and track.residual_gain_db >= 1.0
        )
        if joint_support >= threshold or localized_strong_event:
            continue
        track.accepted = False
        track.rejection_reason = (
            "持续性加权谱能量不足"
            f"（energy×coverage={joint_support:.3f} < {threshold:.3f}）"
        )
    return tracks


def select_whole_component_subset(
    reference: np.ndarray,
    components: np.ndarray,
    max_count: int,
    min_gain_db: float,
) -> list[int]:
    """Greedily prune whole-record components using the same residual criterion."""

    rows = np.asarray(components, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[0] == 0 or max_count <= 0:
        return []
    current = np.zeros(rows.shape[1], dtype=np.float32)
    current_snr = _snr_db(reference, current)
    remaining = set(range(rows.shape[0]))
    selected: list[int] = []
    while remaining and len(selected) < int(max_count):
        best_idx = -1
        best_snr = -float("inf")
        for idx in remaining:
            candidate_snr = _snr_db(reference, current + rows[idx])
            if candidate_snr > best_snr:
                best_idx = idx
                best_snr = candidate_snr
        gain = best_snr - current_snr
        if best_idx < 0 or gain < min_gain_db:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
        current = current + rows[best_idx]
        current_snr = best_snr
    return selected


def apply_concurrent_count_cap(
    tracks: list[GlobalTrack],
    max_count: int,
) -> list[GlobalTrack]:
    accepted = sorted(
        (track for track in tracks if track.accepted),
        key=lambda item: item.score,
        reverse=True,
    )
    max_count = max(1, int(max_count))
    for track in accepted[max_count:]:
        track.accepted = False
        track.rejection_reason = f"超过整段/跨窗/TFR 联合计数上界 K={max_count}"
    return tracks


def combine_count_evidence(
    whole_count: int,
    whole_confidence: float,
    local_median: int,
    tfr_count: dict[str, Any],
    max_components: int,
) -> tuple[int, str]:
    strong_p75 = float(tfr_count.get("strong_count_p75", 0.0))
    tfr_recommended = int(tfr_count.get("recommended_count", 1))
    if whole_count <= 1 and strong_p75 <= 1.0:
        return 1, "整段网络与强脊线计数均支持单分量，保留 K=1。"
    if strong_p75 <= 1.0 and whole_count <= 2 and local_median <= 2:
        return 1, "强脊线在至少 75% 时帧中均为单分量，抑制弱旁瓣导致的 K=2 过计数。"
    if whole_count >= 6 and whole_confidence < 0.55:
        return 5, "K=6 置信度不足 0.55，先按 K≤5 保守裁剪；仅强证据才开放第六分量。"
    if whole_confidence >= 0.30:
        count = max(1, min(max_components, int(whole_count)))
        return count, f"整段计数置信度 {whole_confidence:.3f} 达标，以 K={count} 作为跨窗上界。"
    count = int(
        np.clip(
            np.rint((float(whole_count) + float(local_median) + float(tfr_recommended)) / 3.0),
            1,
            max_components,
        )
    )
    return (
        count,
        "整段计数置信度不足，采用整段网络、局部窗口中位数和 TFR 同时脊线数的稳健融合。",
    )


def estimate_concurrent_tfr_count(
    signal: np.ndarray,
    fs: float,
    max_components: int = 6,
) -> dict[str, Any]:
    """Estimate how many ridges coexist in a frame without using network K."""

    values = np.asarray(signal, dtype=np.float64)
    nperseg = min(1024, max(128, 2 ** int(np.floor(np.log2(max(128, values.size // 14))))))
    noverlap = int(0.75 * nperseg)
    _, _, zxx = stft(
        values - np.mean(values),
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
    )
    db = 20.0 * np.log10(np.abs(zxx) + 1.0e-10)
    strong_counts: list[int] = []
    weak_counts: list[int] = []
    min_distance = max(2, int(round(0.012 * db.shape[0])))
    for frame in db.T:
        smooth = np.convolve(frame, np.ones(3) / 3.0, mode="same")
        peak = float(np.max(smooth))
        floor = float(np.median(smooth))
        strong, _ = find_peaks(
            smooth,
            height=max(floor + 6.0, peak - 14.0),
            prominence=3.5,
            distance=min_distance,
        )
        weak, _ = find_peaks(
            smooth,
            height=max(floor + 4.0, peak - 20.0),
            prominence=2.5,
            distance=min_distance,
        )
        strong_counts.append(min(max_components, int(strong.size)))
        weak_counts.append(min(max_components, int(weak.size)))
    if not strong_counts:
        recommended = 1
    else:
        strong_q = int(np.rint(np.percentile(strong_counts, 75.0)))
        weak_q = int(np.rint(np.percentile(weak_counts, 60.0)))
        recommended = max(1, min(max_components, max(strong_q, weak_q)))
    return {
        "recommended_count": recommended,
        "strong_count_median": float(np.median(strong_counts)) if strong_counts else 0.0,
        "strong_count_p75": float(np.percentile(strong_counts, 75.0)) if strong_counts else 0.0,
        "weak_count_median": float(np.median(weak_counts)) if weak_counts else 0.0,
        "weak_count_p75": float(np.percentile(weak_counts, 75.0)) if weak_counts else 0.0,
        "frame_count": len(strong_counts),
    }


def save_adaptive_plot(
    path: Path,
    signal: np.ndarray,
    fs: float,
    if_hz: np.ndarray,
    reconstruction: np.ndarray,
    label: str,
    snr_db: float,
) -> None:
    values = np.asarray(signal, dtype=np.float64)
    nperseg = min(512, max(128, 2 ** int(np.floor(np.log2(max(128, values.size // 12))))))
    noverlap = int(0.75 * nperseg)
    freq, times, zxx = stft(values, fs=fs, nperseg=nperseg, noverlap=noverlap, boundary=None)
    spec = 20.0 * np.log10(np.abs(zxx) + 1.0e-8)
    t = np.arange(values.size) / fs
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 7.2), constrained_layout=True)
    axes[0].pcolormesh(times, freq, spec, shading="auto", cmap="magma")
    for idx, curve in enumerate(if_hz):
        axes[0].plot(t, curve, "--", linewidth=1.35, label=f"融合 IF {idx + 1}")
    axes[0].set_ylim(0.0, fs / 2.0)
    axes[0].set_ylabel("频率（Hz）")
    axes[0].set_title(f"{label}｜频率循环数自适应入口与跨窗融合")
    if len(if_hz):
        axes[0].legend(loc="upper right", fontsize=8)
    centered = values - np.mean(values)
    axes[1].plot(t, centered, color="#64748b", linewidth=0.7, alpha=0.72, label="输入")
    axes[1].plot(t, reconstruction, color="#f59e0b", linewidth=0.8, label="跨窗重构")
    axes[1].plot(t, centered - reconstruction, color="#ef4444", linewidth=0.55, alpha=0.65, label="残差")
    axes[1].set_xlabel("时间（s）")
    axes[1].set_ylabel("幅值")
    axes[1].set_title(f"全记录重构 SNR = {snr_db:.2f} dB")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def _robust_tfr_peaks(
    signal: np.ndarray,
    fs: float,
    cfg: AdaptiveEntryConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nperseg = min(1024, max(128, 2 ** int(np.floor(np.log2(max(128, signal.size // 10))))))
    noverlap = int(0.75 * nperseg)
    freq, _, zxx = stft(
        signal - np.mean(signal),
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
    )
    # A 90th-percentile envelope retains frequencies visited during run-up or
    # run-down, while still rejecting isolated single-frame impulses.
    robust_power = np.percentile(np.abs(zxx) ** 2, 90.0, axis=1)
    score_db = 10.0 * np.log10(robust_power + 1.0e-15)
    smooth_bins = max(3, int(round(0.01 * score_db.size)) | 1)
    kernel = np.ones(smooth_bins, dtype=np.float64) / smooth_bins
    smooth = np.convolve(score_db, kernel, mode="same")
    positive = freq > max(fs / signal.size, 0.0)
    floor = float(np.median(smooth[positive])) if np.any(positive) else float(np.median(smooth))
    distance = max(2, int(round(0.008 * freq.size)))
    peaks, props = find_peaks(
        smooth,
        prominence=cfg.peak_prominence_db,
        height=floor + cfg.peak_floor_db,
        distance=distance,
    )
    peaks = peaks[positive[peaks]]
    if peaks.size > cfg.max_spectral_peaks:
        strengths = props.get("peak_heights", smooth[peaks])
        order = np.argsort(strengths)[-cfg.max_spectral_peaks :]
        peaks = np.sort(peaks[order])
    return freq, smooth - floor, peaks


def _spectral_quantile_fallback(freq: np.ndarray, score_db: np.ndarray) -> np.ndarray:
    weights = np.power(10.0, (score_db - np.max(score_db)) / 10.0)
    weights[freq <= 0] = 0.0
    cumulative = np.cumsum(weights)
    if cumulative[-1] <= 0:
        return np.asarray([max(float(freq[1]), 1.0)], dtype=np.float64)
    cumulative /= cumulative[-1]
    return np.asarray(
        [
            float(freq[np.searchsorted(cumulative, 0.15)]),
            float(freq[np.searchsorted(cumulative, 0.85)]),
        ]
    )


def _cluster_spectral_peaks(
    peak_freqs: np.ndarray,
    peak_scores: np.ndarray,
    cfg: AdaptiveEntryConfig,
) -> list[np.ndarray]:
    if peak_freqs.size == 0:
        return []
    clusters: list[list[float]] = [[float(peak_freqs[0])]]
    for value in peak_freqs[1:]:
        current = clusters[-1]
        proposed_low = min(current[0], float(value))
        proposed_high = max(current[-1], float(value))
        if proposed_high / max(proposed_low, 1.0e-6) <= cfg.band_ratio_limit:
            current.append(float(value))
        else:
            clusters.append([float(value)])
    if len(clusters) > cfg.max_bands:
        scored = []
        for cluster in clusters:
            mask = np.isin(peak_freqs, np.asarray(cluster))
            scored.append(float(np.max(peak_scores[mask])) if np.any(mask) else -np.inf)
        keep = np.argsort(scored)[-cfg.max_bands :]
        clusters = [clusters[idx] for idx in sorted(keep)]
    return [np.asarray(cluster, dtype=np.float64) for cluster in clusters]


def _window_starts(
    n_samples: int,
    window_samples: int,
    overlap_fraction: float,
    max_windows: int,
) -> list[int]:
    if window_samples >= n_samples:
        return [0]
    hop = max(1, int(round(window_samples * (1.0 - overlap_fraction))))
    starts = list(range(0, n_samples - window_samples + 1, hop))
    last = n_samples - window_samples
    if starts[-1] != last:
        starts.append(last)
    if len(starts) > max_windows:
        indices = np.unique(np.rint(np.linspace(0, len(starts) - 1, max_windows)).astype(int))
        starts = [starts[idx] for idx in indices]
    return starts


def _filter_band(signal: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    nyquist = fs / 2.0
    low = max(0.0, float(low_hz))
    high = min(0.495 * fs, float(high_hz))
    if low <= fs / signal.size and high >= 0.48 * fs:
        return np.asarray(signal, dtype=np.float32)
    if low <= fs / signal.size:
        sos = butter(6, high, btype="lowpass", fs=fs, output="sos")
    elif high >= 0.48 * fs:
        sos = butter(6, low, btype="highpass", fs=fs, output="sos")
    else:
        sos = butter(6, [low, high], btype="bandpass", fs=fs, output="sos")
    try:
        return sosfiltfilt(sos, signal).astype(np.float32)
    except ValueError:
        return np.asarray(signal, dtype=np.float32)


def _leave_one_component_out_gains(signal: np.ndarray, components: np.ndarray) -> list[float]:
    if components.size == 0:
        return []
    reconstruction = np.sum(components, axis=0)
    full_snr = _snr_db(signal, reconstruction)
    return [
        float(full_snr - _snr_db(signal, reconstruction - component))
        for component in components
    ]


def _ridge_spectral_support(signal: np.ndarray, fs: float, if_hz: np.ndarray) -> float:
    nperseg = min(256, max(64, 2 ** int(np.floor(np.log2(max(64, signal.size // 4))))))
    noverlap = int(0.75 * nperseg)
    freq, times, zxx = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, boundary=None)
    magnitude = np.abs(zxx)
    if magnitude.shape[1] == 0:
        return 0.0
    curve_time = np.linspace(0.0, signal.size / fs, if_hz.size)
    ridge = np.interp(times, curve_time, if_hz)
    # Out-of-band ridges must score zero, not adsorb onto the edge STFT bin.
    in_band = (ridge >= freq[0]) & (ridge <= freq[-1])
    indices = np.clip(np.searchsorted(freq, ridge), 0, freq.size - 1)
    peak = np.max(magnitude, axis=0) + 1.0e-9
    support = np.where(in_band, magnitude[indices, np.arange(indices.size)] / peak, 0.0)
    return float(np.median(support))


def _track_candidate_cost(track: GlobalTrack, candidate: LocalCandidate) -> float:
    best = float("inf")
    for segment in track.segments[-4:]:
        start = max(segment.time_s[0], candidate.time_s[0])
        end = min(segment.time_s[-1], candidate.time_s[-1])
        if end > start:
            grid = np.linspace(start, end, 64)
            left = np.interp(grid, segment.time_s, segment.if_hz)
            right = np.interp(grid, candidate.time_s, candidate.if_hz)
            scale = max(4.0, 0.10 * float(np.median(np.abs(np.concatenate([left, right])))))
            cost = float(np.median(np.abs(left - right)) / scale)
        else:
            gap = min(abs(candidate.time_s[0] - segment.time_s[-1]), abs(segment.time_s[0] - candidate.time_s[-1]))
            if gap > 1.5 * max(
                segment.time_s[-1] - segment.time_s[0],
                candidate.time_s[-1] - candidate.time_s[0],
            ):
                continue
            left = float(segment.if_hz[-1])
            right = float(candidate.if_hz[0])
            scale = max(4.0, 0.10 * 0.5 * (abs(left) + abs(right)))
            cost = abs(left - right) / scale + 0.15 * gap
        if segment.band_index != candidate.band_index:
            cost += 0.08
        best = min(best, cost)
    return best


def _merge_duplicate_tracks(tracks: list[GlobalTrack], cfg: AdaptiveEntryConfig) -> list[GlobalTrack]:
    merged: list[GlobalTrack] = []
    for track in sorted(tracks, key=lambda item: len(item.segments), reverse=True):
        target = None
        for existing in merged:
            if _tracks_are_duplicates(existing, track, cfg):
                target = existing
                break
        if target is None:
            track.track_id = len(merged)
            merged.append(track)
        else:
            existing_ids = {segment.candidate_id for segment in target.segments}
            target.segments.extend(
                segment for segment in track.segments if segment.candidate_id not in existing_ids
            )
    return merged


def _tracks_are_duplicates(
    left: GlobalTrack,
    right: GlobalTrack,
    cfg: AdaptiveEntryConfig,
) -> bool:
    normalized_if_costs: list[float] = []
    correlations: list[float] = []
    for first in left.segments:
        for second in right.segments:
            overlap_start = max(first.start, second.start)
            overlap_end = min(first.end, second.end)
            if overlap_end - overlap_start < 32:
                continue
            source_index = np.arange(overlap_start, overlap_end)
            time_s = source_index / first.fs
            first_if = np.interp(time_s, first.time_s, first.if_hz)
            second_if = np.interp(time_s, second.time_s, second.if_hz)
            scale = max(4.0, 0.10 * float(np.median(np.abs(np.concatenate([first_if, second_if])))))
            normalized_if_costs.append(float(np.median(np.abs(first_if - second_if)) / scale))
            first_component = first.component[
                overlap_start - first.start : overlap_end - first.start
            ]
            second_component = second.component[
                overlap_start - second.start : overlap_end - second.start
            ]
            if np.std(first_component) > 1.0e-7 and np.std(second_component) > 1.0e-7:
                correlations.append(
                    float(abs(np.corrcoef(first_component, second_component)[0, 1]))
                )
    if not normalized_if_costs or not correlations:
        return False
    return (
        float(np.median(normalized_if_costs)) <= cfg.duplicate_cost_threshold
        and float(np.median(correlations)) >= cfg.duplicate_component_correlation
    )


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    start, end = ordered[0]
    for next_start, next_end in ordered[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return total + end - start


def _resample_1d(values: np.ndarray, target_samples: int) -> np.ndarray:
    if values.size == target_samples:
        return np.asarray(values, dtype=np.float32)
    source = np.linspace(0.0, 1.0, values.size)
    target = np.linspace(0.0, 1.0, target_samples)
    return np.interp(target, source, values).astype(np.float32)


def _snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    signal_power = float(np.mean(np.square(ref))) + 1.0e-9
    residual_power = float(np.mean(np.square(ref - est))) + 1.0e-9
    return float(10.0 * np.log10(signal_power / residual_power))


def _track_to_json(track: GlobalTrack) -> dict[str, Any]:
    return {
        "track_id": track.track_id,
        "accepted": track.accepted,
        "score": track.score,
        "persistence": track.persistence,
        "spectral_support": track.spectral_support,
        "residual_gain_db": track.residual_gain_db,
        "component_energy_ratio": track.component_energy_ratio,
        "count_confidence": track.count_confidence,
        "rejection_reason": track.rejection_reason,
        "segment_count": len(track.segments),
        "candidate_ids": [segment.candidate_id for segment in track.segments],
    }
