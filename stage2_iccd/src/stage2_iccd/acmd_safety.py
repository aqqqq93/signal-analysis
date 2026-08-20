from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import stft


def evaluate_acmd_safety_gate(
    signal: np.ndarray,
    initial_if_hz: np.ndarray,
    candidate_if_hz: np.ndarray,
    window_metrics: dict[str, Any],
    initial_global_snr_db: float,
    candidate_global_snr_db: float,
    domain_allowed: bool,
    min_window_gain_db: float = 0.05,
    max_window_loss_db: float = 0.05,
    min_global_gain_db: float = 0.05,
    max_roughness_ratio: float = 1.15,
    min_ridge_alignment_delta: float = -0.02,
    max_identity_drift_fraction: float = 0.08,
) -> dict[str, Any]:
    """Five-part ACMD gate: domain, local/global gain, ridge and geometry."""

    signal_values = np.asarray(signal, dtype=np.float32).reshape(-1)
    initial = np.asarray(initial_if_hz, dtype=np.float32)
    candidate = np.asarray(candidate_if_hz, dtype=np.float32)
    if initial.shape != candidate.shape:
        raise ValueError("Initial and candidate IF arrays must have the same shape.")
    global_gain = float(candidate_global_snr_db - initial_global_snr_db)
    initial_roughness = _roughness(initial)
    candidate_roughness = _roughness(candidate)
    roughness_ratio = candidate_roughness / max(initial_roughness, 1.0e-6)
    initial_support = ridge_alignment_score(signal_values, initial, fs=1024.0)
    candidate_support = ridge_alignment_score(signal_values, candidate, fs=1024.0)
    alignment_delta = candidate_support - initial_support
    identity_drift_rms = float(np.sqrt(np.mean(np.square(candidate - initial))))
    frequency_span = max(
        1.0,
        float(np.percentile(initial, 95.0) - np.percentile(initial, 5.0)),
    )
    identity_limit = max(8.0, max_identity_drift_fraction * frequency_span)
    checks = {
        "domain_admission": bool(domain_allowed),
        "window_mean_gain": float(window_metrics.get("gated_gain_mean_db", -np.inf))
        >= min_window_gain_db,
        "window_worst_loss": float(window_metrics.get("gated_gain_min_db", -np.inf))
        >= -max_window_loss_db,
        "global_gain": global_gain >= min_global_gain_db,
        "ridge_alignment": alignment_delta >= min_ridge_alignment_delta,
        "roughness": roughness_ratio <= max_roughness_ratio,
        "identity_drift": identity_drift_rms <= identity_limit,
    }
    activated = all(checks.values())
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "activated": activated,
        "checks": checks,
        "failed_checks": failed,
        "domain_allowed": bool(domain_allowed),
        "window_gain_mean_db": float(window_metrics.get("gated_gain_mean_db", float("nan"))),
        "window_gain_min_db": float(window_metrics.get("gated_gain_min_db", float("nan"))),
        "global_gain_db": global_gain,
        "initial_ridge_alignment": initial_support,
        "candidate_ridge_alignment": candidate_support,
        "ridge_alignment_delta": alignment_delta,
        "initial_roughness": initial_roughness,
        "candidate_roughness": candidate_roughness,
        "roughness_ratio": roughness_ratio,
        "roughness_ratio_limit": max_roughness_ratio,
        "identity_drift_rms_hz": identity_drift_rms,
        "identity_drift_limit_hz": identity_limit,
        "decision": (
            "ACMD 通过领域、局部/全局收益、脊线一致性、粗糙度和身份漂移五类安全门。"
            if activated
            else f"ACMD 保持旁路；未通过：{', '.join(failed)}。"
        ),
    }


def ridge_alignment_score(
    signal: np.ndarray,
    if_hz: np.ndarray,
    fs: float,
) -> float:
    values = np.asarray(signal, dtype=np.float64)
    curves = np.asarray(if_hz, dtype=np.float64)
    nperseg = min(256, max(64, 2 ** int(np.floor(np.log2(max(64, values.size // 4))))))
    noverlap = int(0.75 * nperseg)
    frequency, times, zxx = stft(
        values,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
    )
    magnitude = np.abs(zxx)
    if magnitude.shape[1] == 0 or curves.size == 0:
        return 0.0
    curve_time = np.linspace(0.0, values.size / fs, curves.shape[-1])
    peak = np.max(magnitude, axis=0) + 1.0e-9
    rows = []
    for curve in curves:
        local = np.interp(times, curve_time, curve)
        # Out-of-band ridges score zero instead of adsorbing onto the edge bin.
        in_band = (local >= frequency[0]) & (local <= frequency[-1])
        indices = np.clip(np.searchsorted(frequency, local), 0, frequency.size - 1)
        rows.append(np.where(in_band, magnitude[indices, np.arange(indices.size)] / peak, 0.0))
    return float(np.mean(np.median(np.stack(rows, axis=0), axis=1)))


def _roughness(if_hz: np.ndarray) -> float:
    values = np.asarray(if_hz, dtype=np.float64)
    if values.shape[-1] < 3:
        return 0.0
    second = values[..., 2:] - 2.0 * values[..., 1:-1] + values[..., :-2]
    return float(np.sqrt(np.mean(np.square(second))))
