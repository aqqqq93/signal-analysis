from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


ROOT = Path("stage2_iccd/runs/blind_20260817")
FONT = Path("C:/Windows/Fonts/simhei.ttf")
if FONT.exists():
    font_manager.fontManager.addfont(FONT)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def active_metrics(name: str) -> list[float]:
    payload = json.loads((ROOT / name / "active_count_metrics.json").read_text())
    rows = [
        row
        for row in payload["rows"]
        if row["scenario"] not in {"aggregate", "ood_reject"}
    ]
    middle = [row for row in rows if 2 <= row["active_components"] <= 5]
    return [
        100.0 * float(np.mean([row["accuracy"] for row in rows])),
        100.0 * float(np.mean([row["accuracy"] for row in middle])),
        100.0 * float(np.mean([row["within_one_accuracy"] for row in rows])),
    ]


def signed_metrics(name: str) -> list[float]:
    metrics = json.loads(
        (ROOT / name / "signed_iq_synthetic_metrics.json").read_text()
    )["aggregate"]
    return [
        metrics["stable_if_mae_hz"],
        metrics["stable_crossing_mae_hz"],
        metrics["stable_identity_jitter_rms_hz"],
    ]


def main() -> None:
    active = [
        active_metrics("active_v3"),
        active_metrics("active_v4"),
        active_metrics("active_gated_v2"),
    ]
    signed = [
        signed_metrics("signed_v1_channel_smooth"),
        signed_metrics("signed_v2"),
    ]
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12.8, 4.8),
        constrained_layout=True,
    )
    x = np.arange(3)
    width = 0.24
    for index, (label, color) in enumerate(
        zip(
            ["v3 通用模型", "v4 中间专家", "置信门控路由"],
            ["#475569", "#f59e0b", "#2563eb"],
            strict=True,
        )
    ):
        axes[0].bar(x + (index - 1) * width, active[index], width, label=label, color=color)
    axes[0].set_xticks(x, ["全部 K 精确率", "K=2–5 精确率", "±1 准确率"])
    axes[0].set_ylabel("准确率（%）")
    axes[0].set_title("active-count 固定种子盲测")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.2)

    width = 0.34
    axes[1].bar(x - width / 2, signed[0], width, label="I/Q v1", color="#94a3b8")
    axes[1].bar(x + width / 2, signed[1], width, label="I/Q v2", color="#10b981")
    axes[1].set_xticks(
        x,
        ["IF MAE（Hz）", "交叉区 MAE（Hz）", "身份抖动 RMS（Hz）"],
    )
    axes[1].set_title("雷达身份连续性固定种子盲测")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.2)
    figure.savefig("stage2_iccd/reports/active_radar_blind_comparison.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
