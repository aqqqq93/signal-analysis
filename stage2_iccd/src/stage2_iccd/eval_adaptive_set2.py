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

from .adaptive_inference import AdaptiveEntryConfig, AdaptiveStage2Inference
from .pipeline import P15PipelineConfig
from .real_signal_set2_validation import load_set2_signal, reference_if_metrics


_SIMHEI = Path("C:/Windows/Fonts/simhei.ttf")
if _SIMHEI.exists():
    font_manager.fontManager.addfont(_SIMHEI)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def evaluate(
    config_path: str | Path,
    output_dir: str | Path,
    active_checkpoint: str | Path,
    middle_active_checkpoint: str | Path | None = None,
    repo_root: str | Path = ".",
    names: set[str] | None = None,
    device: str = "auto",
    takeover_selector: str | Path | None = None,
    takeover_threshold: float = 0.5,
    middle_b_active_checkpoint: str | Path | None = None,
    middle_c_active_checkpoint: str | Path | None = None,
    middle_d_active_checkpoint: str | Path | None = None,
    takeover_endpoint_threshold: float | None = None,
) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    config = json.loads((repo / config_path).read_text(encoding="utf-8"))
    output = (repo / output_dir).resolve()
    pipeline_cfg = P15PipelineConfig(
        active_checkpoint=str((repo / active_checkpoint).resolve()),
        middle_active_checkpoint=(
            str((repo / middle_active_checkpoint).resolve())
            if middle_active_checkpoint is not None
            else None
        ),
        middle_b_active_checkpoint=(
            str((repo / middle_b_active_checkpoint).resolve())
            if middle_b_active_checkpoint is not None
            else None
        ),
        middle_c_active_checkpoint=(
            str((repo / middle_c_active_checkpoint).resolve())
            if middle_c_active_checkpoint is not None
            else None
        ),
        middle_d_active_checkpoint=(
            str((repo / middle_d_active_checkpoint).resolve())
            if middle_d_active_checkpoint is not None
            else None
        ),
        takeover_selector_checkpoint=(
            str((repo / takeover_selector).resolve())
            if takeover_selector is not None
            else None
        ),
        takeover_threshold=float(takeover_threshold),
        takeover_endpoint_threshold=(
            float(takeover_endpoint_threshold) if takeover_endpoint_threshold is not None else None
        ),
        three_checkpoint=str((repo / "stage2_iccd/runs/three_component_stft_candidate_p25/latest.pt").resolve()),
        variable_checkpoint=str((repo / "stage2_iccd/runs/gear_variable_1to6_p1/latest.pt").resolve()),
        crossing_checkpoint=str((repo / "stage2_iccd/runs/crossing_first_candidate_p25/latest.pt").resolve()),
        use_scenario_hints=False,
    )
    engine = AdaptiveStage2Inference(
        pipeline_cfg,
        AdaptiveEntryConfig(max_windows_per_band=8),
        device_name=device,
    )
    rows = []
    for spec in config["datasets"]:
        name = str(spec["name"])
        if names and name not in names:
            continue
        if str(spec.get("kind", "mat")) == "complex_txt":
            continue
        signal, fs, meta = load_set2_signal(spec, repo)
        result = engine.infer(
            signal,
            fs,
            output / name,
            label=str(spec["label_zh"]),
        )
        expected = spec.get("expected_components")
        reference = reference_if_metrics(spec, repo, result["if_hz"])
        row = {
            "name": name,
            "label_zh": spec["label_zh"],
            **meta,
            "expected_components": int(expected) if expected is not None else None,
            "predicted_components": int(result["active_pred"]),
            "count_error": (
                int(result["active_pred"]) - int(expected)
                if expected is not None
                else None
            ),
            "selected_output_mode": result["selected_output_mode"],
            "reconstruction_snr_db": float(result["reconstruction_snr_db"]),
            "whole_record_candidate": result["whole_record_candidate"],
            "count_consensus": result["count_consensus"],
            "local_candidate_count": result["local_candidate_count"],
            "fused_track_count": result["fused_track_count"],
            "reference_if": reference,
            "plot_path": str(output / name / "adaptive_result.png"),
        }
        rows.append(row)
        print(
            f"[adaptive-set2] {name}: K={row['predicted_components']}, "
            f"mode={row['selected_output_mode']}, SNR={row['reconstruction_snr_db']:.2f} dB",
            flush=True,
        )
    known = [row for row in rows if row["expected_components"] is not None]
    summary = {
        "dataset_count": len(rows),
        "known_count_dataset_count": len(known),
        "exact_count_accuracy": float(
            np.mean(
                [
                    row["predicted_components"] == row["expected_components"]
                    for row in known
                ]
            )
        )
        if known
        else None,
        "within_one_accuracy": float(
            np.mean(
                [
                    abs(row["predicted_components"] - row["expected_components"]) <= 1
                    for row in known
                ]
            )
        )
        if known
        else None,
        "mean_reconstruction_snr_db": float(
            np.mean([row["reconstruction_snr_db"] for row in rows])
        ),
        "adaptive_selected": [
            row["name"] for row in rows if row["selected_output_mode"] == "adaptive_windows"
        ],
        "safety_fallback": [
            row["name"]
            for row in rows
            if row["selected_output_mode"] == "whole_record_safety_fallback"
        ],
    }
    payload = {
        "active_checkpoint": str((repo / active_checkpoint).resolve()),
        "summary": summary,
        "rows": rows,
    }
    if takeover_selector is not None:
        payload["takeover_selector"] = str((repo / takeover_selector).resolve())
        payload["takeover_threshold"] = float(takeover_threshold)
        if takeover_endpoint_threshold is not None:
            payload["takeover_endpoint_threshold"] = float(takeover_endpoint_threshold)
    if middle_b_active_checkpoint is not None:
        payload["middle_b_active_checkpoint"] = str((repo / middle_b_active_checkpoint).resolve())
    if middle_c_active_checkpoint is not None:
        payload["middle_c_active_checkpoint"] = str((repo / middle_c_active_checkpoint).resolve())
    if middle_d_active_checkpoint is not None:
        payload["middle_d_active_checkpoint"] = str((repo / middle_d_active_checkpoint).resolve())
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "report_zh.md").write_text(build_report(payload), encoding="utf-8")
    save_summary_plot(rows, output / "summary.png")
    return payload


def build_report(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# 频率循环数自适应入口：第二组实测回归",
        "",
        f"- 已知计数精确率：{summary['exact_count_accuracy']:.1%}",
        f"- ±1 计数准确率：{summary['within_one_accuracy']:.1%}",
        f"- 平均全记录重构 SNR：{summary['mean_reconstruction_snr_db']:.2f} dB",
        f"- 自适应窗口接管：{', '.join(summary['adaptive_selected']) or '无'}",
        f"- 整段安全回退：{', '.join(summary['safety_fallback']) or '无'}",
        "",
        "| 数据 | 论文 K | 输出 K | 输出方式 | 全记录 SNR | 整段候选 K |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for row in payload["rows"]:
        expected = "未知" if row["expected_components"] is None else row["expected_components"]
        lines.append(
            f"| {row['label_zh']} | {expected} | {row['predicted_components']} | "
            f"{row['selected_output_mode']} | {row['reconstruction_snr_db']:.2f} | "
            f"{row['whole_record_candidate']['active_pred']} |"
        )
    return "\n".join(lines) + "\n"


def save_summary_plot(rows: list[dict[str, Any]], path: Path) -> None:
    labels = [row["label_zh"] for row in rows]
    x = np.arange(len(rows))
    predicted = [row["predicted_components"] for row in rows]
    expected = [
        np.nan if row["expected_components"] is None else row["expected_components"]
        for row in rows
    ]
    snr = [row["reconstruction_snr_db"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(12.2, 7.8), constrained_layout=True)
    axes[0].bar(x, snr, color="#2563eb")
    axes[0].set_ylabel("全记录重构 SNR（dB）")
    axes[0].set_xticks(x, labels, rotation=25, ha="right")
    axes[0].grid(axis="y", alpha=0.22)
    axes[1].plot(x, predicted, "o-", label="自适应输出 K")
    axes[1].plot(x, expected, "k*--", label="论文已知 K")
    axes[1].set_ylim(0.5, 6.5)
    axes[1].set_ylabel("分量数")
    axes[1].set_xticks(x, labels, rotation=25, ha="right")
    axes[1].grid(alpha=0.22)
    axes[1].legend()
    fig.suptitle("频率循环数自适应入口与跨窗联合裁剪")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="stage2_iccd/configs/real_signal_set2_validation.json")
    parser.add_argument("--output-dir", default="stage2_iccd/runs/adaptive_set2_v1")
    parser.add_argument("--active-checkpoint", required=True)
    parser.add_argument("--middle-active-checkpoint", default=None)
    parser.add_argument("--middle-b-active-checkpoint", default=None)
    parser.add_argument("--middle-c-active-checkpoint", default=None)
    parser.add_argument("--middle-d-active-checkpoint", default=None)
    parser.add_argument("--takeover-selector", default=None)
    parser.add_argument("--takeover-threshold", type=float, default=0.5)
    parser.add_argument("--takeover-endpoint-threshold", type=float, default=None)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--names", nargs="*", default=None)
    args = parser.parse_args()
    payload = evaluate(
        args.config,
        args.output_dir,
        args.active_checkpoint,
        middle_active_checkpoint=args.middle_active_checkpoint,
        repo_root=args.repo_root,
        names=set(args.names) if args.names else None,
        device=args.device,
        takeover_selector=args.takeover_selector,
        takeover_threshold=args.takeover_threshold,
        middle_b_active_checkpoint=args.middle_b_active_checkpoint,
        middle_c_active_checkpoint=args.middle_c_active_checkpoint,
        middle_d_active_checkpoint=args.middle_d_active_checkpoint,
        takeover_endpoint_threshold=args.takeover_endpoint_threshold,
    )
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
