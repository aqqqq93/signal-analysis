from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, stft

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "output" / "pdf"
TMP_DIR = REPO / "tmp" / "pdfs" / "real_measurement_detailed_20260731"
FIG_DIR = TMP_DIR / "figures"
OUTPUT_PDF = OUT_DIR / "实测数据逐项验证与优缺点报告_20260731.pdf"

DATA1_SUMMARY = REPO / "stage2_iccd/runs/real_signal_validation_v2_1to6/summary.json"
SET2_V2_SUMMARY = REPO / "stage2_iccd/runs/adaptive_set2_v2/summary.json"
SET2_V6_SUMMARY = REPO / "stage2_iccd/runs/adaptive_set2_v6_gated_known/summary.json"
SET2_CONFIG = REPO / "stage2_iccd/configs/real_signal_set2_validation.json"
RADAR_V1_METRICS = REPO / "stage2_iccd/runs/signed_iq_radar_v1/real_radar/signed_iq_metrics.json"
RADAR_V2_METRICS = REPO / "stage2_iccd/runs/signed_iq_radar_v2_identity/real_radar/signed_iq_metrics.json"


SIMHEI = Path("C:/Windows/Fonts/simhei.ttf")
MSYH = Path("C:/Windows/Fonts/msyh.ttc")
FONT_PATH = SIMHEI if SIMHEI.exists() else MSYH
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PDF_FONT = "SimHeiPDF"
if FONT_PATH.exists():
    pdfmetrics.registerFont(TTFont(PDF_FONT, str(FONT_PATH)))
else:
    PDF_FONT = "Helvetica"


NAVY = colors.HexColor("#15375B")
BLUE = colors.HexColor("#1C6FA8")
TEAL = colors.HexColor("#168A8A")
ORANGE = colors.HexColor("#E58B2A")
RED = colors.HexColor("#C84A46")
GREEN = colors.HexColor("#3D8B5A")
PALE_BLUE = colors.HexColor("#EAF2F8")
PALE_ORANGE = colors.HexColor("#FFF3E4")
PALE_RED = colors.HexColor("#FCEBEA")
PALE_GREEN = colors.HexColor("#EAF6EE")
LIGHT = colors.HexColor("#F5F7FA")
MID = colors.HexColor("#617386")
DARK = colors.HexColor("#243444")

PAGE_W, PAGE_H = landscape(A4)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resample_1d(values: np.ndarray, n: int) -> np.ndarray:
    values = np.asarray(values).reshape(-1)
    if values.size == n:
        return values.astype(np.float64)
    src = np.linspace(0.0, 1.0, values.size)
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, values).astype(np.float64)


def prepare_stage1_signal(values: np.ndarray, n: int = 1024) -> np.ndarray:
    values = resample_1d(np.asarray(values, dtype=np.float64), n)
    std = max(float(values.std()), 1.0e-6)
    return (values - float(values.mean())) / std


def load_set2_signal(spec: dict[str, Any]) -> tuple[np.ndarray, float]:
    path = REPO / str(spec["signal_path"])
    kind = str(spec.get("kind", "mat"))
    if kind == "mat":
        payload = loadmat(path)
        raw = np.asarray(payload[str(spec["signal_key"])])
        if raw.ndim == 2 and raw.shape[0] > 1 and raw.shape[1] > 1:
            raw = raw[:, int(spec.get("channel", 0))]
        signal = np.asarray(raw).reshape(-1).astype(np.float64)
        fs = float(spec["fs"]) if spec.get("fs") is not None else float(
            np.asarray(payload[str(spec["fs_key"])]).reshape(-1)[0]
        )
    elif kind == "complex_txt":
        values = np.loadtxt(path)
        complex_signal = values[:, 0] + 1j * values[:, 1]
        projection = str(spec.get("complex_projection", "real"))
        signal = (
            complex_signal.real
            if projection == "real"
            else complex_signal.imag
            if projection == "imag"
            else np.abs(complex_signal)
        ).astype(np.float64)
        fs = float(spec["fs"])
    else:
        raise ValueError(kind)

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
        keep = (t > float(segment[0])) & (t < float(segment[1]))
        signal = signal[keep]
    if spec.get("add_awgn_db") is not None:
        rng = np.random.default_rng(int(spec.get("random_seed", 0)))
        power = float(np.mean(np.square(signal)))
        noise_power = power / (10.0 ** (float(spec["add_awgn_db"]) / 10.0))
        signal = signal + rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal.astype(np.float64), float(fs)


def load_radar_iq() -> tuple[np.ndarray, float]:
    path = REPO / "实测数据2/雷达信号数据/Experiment/7.txt"
    values = np.loadtxt(path)
    signal = values[:, 0].astype(np.float64) + 1j * values[:, 1].astype(np.float64)
    signal = signal[::3]
    fs = 1000.0 / 3.0
    t = np.arange(signal.size, dtype=np.float64) / fs
    keep = (t > 0.1) & (t < 4.41)
    return signal[keep], fs


def metric_text(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}{suffix}"


def build_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    data1 = read_json(DATA1_SUMMARY)
    data1_notes = {
        "rub_impact": {
            "adv": ["六分量完整输出，最终重构SNR为23.04 dB。", "ACMD是全部实测记录中唯一通过跨窗一致性门控的样本。"],
            "lim": ["六分量来自三分量主干后的谐波补全，并非active-count独立稳定识别。", "ACMD全记录增益约0.22 dB，收益存在但幅度有限；仍无逐点IF真值。"],
            "verdict": "当前最成熟的机械类结果，可作为ACMD受门控接管的正例。",
        },
        "hydro_shutdown": {
            "adv": ["输出4/4分量，最终重构SNR为7.08 dB。", "与论文多项式参考IF匹配MAE约0.21 Hz，具有额外物理校验。"],
            "lim": ["结果依赖明确的倍频先验与谐波补全。", "ACMD窗口收益为负或不一致，已被安全门拒绝。"],
            "verdict": "频率标度与倍频关系可信，但通用化程度仍受物理先验限制。",
        },
        "bat_echo": {
            "adv": ["三分量网络加残差脊线补全到4/4，重构SNR为17.21 dB。", "验证了短时、高频、强非线性调频信号的入口可用性。"],
            "lim": ["样本仅400点，边缘区间和弱分量身份不稳定。", "部分输出IF超过30 kHz奈奎斯特上限，需增加硬约束并复核频率标度；ACMD未接管。"],
            "verdict": "重构效果较好，但当前IF存在物理越界，不能仅凭SNR判定全部轨迹正确。",
            "status": "partial",
        },
        "gear_healthy": {
            "adv": ["安全门没有强行补足虚假高阶分量，避免用高K制造表面重构收益。"],
            "lim": ["仅输出1/5分量，重构SNR仅1.51 dB，是当前最明显的漏计数案例。", "弱阶次和低能量特征尚未进入active-count与轨迹裁剪的稳定支持区。"],
            "verdict": "当前失败样本，应作为第三组盲测前的重点补强对象。",
        },
        "gear_wear": {
            "adv": ["由旧流程2分量提升到5分量，最终SNR较上一版提升约1.03 dB。", "1-6分量专家与残差补全能够恢复多数弱阶次。"],
            "lim": ["仍为5/6，最弱一阶未稳定通过安全门。", "计数置信度低，IF分段跳变说明STFT脊线失锁仍存在。"],
            "verdict": "有实质进步，但弱第六分量与跨窗连续性仍未解决。",
        },
        "gear_spall": {
            "adv": ["最终重构SNR为15.88 dB，明显优于二分量候选。", "输出5条轨迹，满足论文“至少4条可诊断分量”的下限。"],
            "lim": ["相对参考下限多出1条，可能是真实弱分量，也可能是近频重复计数。", "无逐点真值时，较高SNR不能证明轨迹身份完全正确；ACMD未接管。"],
            "verdict": "重构充分但计数解释仍需转速阶次或人工脊线标注。",
            "status": "partial",
            "expected_label": "≥4",
        },
    }
    for row in data1["rows"]:
        name = row["name"]
        raw = np.load(REPO / f"stage2_iccd/runs/real_signal_validation_v2_1to6/raw_npy/{name}.npy")
        signal = prepare_stage1_signal(raw, 1024)
        duration = float(row["source_duration_s"])
        fs_plot = signal.size / duration
        if_hz = np.load(REPO / f"stage2_iccd/runs/real_signal_validation_v2_1to6/final/{name}/final_if_hz.npy")
        recon = np.load(REPO / f"stage2_iccd/runs/real_signal_validation_v2_1to6/final/{name}/final_reconstruction.npy")
        comp = row.get("completion", {})
        weak = row.get("weak_reference") or {}
        records.append(
            {
                "group": "实测数据1",
                "name": name,
                "label": row["label_zh"],
                "signal": signal,
                "fs": fs_plot,
                "physical_fs": float(row["source_fs"]),
                "duration": duration,
                "if_hz": if_hz,
                "reconstruction": recon,
                "expected": row.get("expected_components"),
                "predicted": row.get("final_components"),
                "snr": comp.get("post_acmd_iccd_snr_db", comp.get("iccd_snr_db")),
                "route": row.get("selected_stage2_candidate"),
                "acmd": bool(comp.get("acmd_applied", False)),
                "reference_mae": weak.get("matched_mae_hz"),
                "status": row.get("status", "validated"),
                "source": row.get("paper_reference", ""),
                **data1_notes[name],
            }
        )

    set2_specs = {s["name"]: s for s in read_json(SET2_CONFIG)["datasets"]}
    set2_v2 = {r["name"]: r for r in read_json(SET2_V2_SUMMARY)["rows"]}
    set2_v6 = {r["name"]: r for r in read_json(SET2_V6_SUMMARY)["rows"]}
    set2_notes = {
        "narwhal_pulse": {
            "adv": ["自适应入口在证据不足时输出K=0，避免把宽带脉冲误写成多条确定IF。"],
            "lim": ["当前没有可用分解结果，重构SNR为0 dB。", "论文未给出确定K，需人工标注或多专家一致标注后再评价。"],
            "verdict": "属于谨慎拒识案例，说明系统会说“不确定”，但尚不能完成有效分解。",
        },
        "dolphin_fs3p": {
            "adv": ["探索性输出4条轨迹，重构SNR约7.48 dB，能覆盖多条主要能量脊线。"],
            "lim": ["没有确定K与逐点IF真值，4条轨迹只能视为候选解释。", "该结果来自早期自适应版本，未参与当前冻结阈值的已知K回归。"],
            "verdict": "重构收益较好，但属于无标签探索结果，不能报告为计数正确。",
        },
        "orca_extra": {
            "adv": ["安全入口没有在低置信片段中强制输出轨迹。"],
            "lim": ["当前K=0且SNR为0 dB，尚不能提供分解。", "片段无参考K，需先确认是否存在持续可分辨的IF。"],
            "verdict": "拒识合理，但任务完成度不足。",
        },
        "ribbon_seal": {
            "adv": ["输出1条主轨迹，保留了最强连续脊线。"],
            "lim": ["重构SNR仅0.41 dB，解释的能量有限。", "原示例二倍抽取未先做抗混叠低通，数据预处理本身需要复核。"],
            "verdict": "仅能作为主脊线初筛，不宜作为完整分解结果。",
        },
        "orca_s2": {
            "adv": ["当前冻结流程输出5/5，修正了早期K=6过计数。", "频率循环数自适应入口与联合裁剪共同保留五条主要IF。"],
            "lim": ["重构SNR仅1.85 dB，轨迹仍有台阶化与局部身份跳变。", "TFR计数证据与网络整段计数并不完全一致，结果依赖联合规则。"],
            "verdict": "计数已正确，轨迹质量与重构质量仍需继续优化。",
        },
        "orca_s1": {
            "adv": ["当前冻结流程输出3/3；整段模型拒识时，跨窗融合仍恢复正确计数。"],
            "lim": ["重构SNR为1.74 dB，跨窗拼接轨迹较碎。", "未知声学分布上的泛化尚未通过独立盲测。"],
            "verdict": "计数正确但轨迹连续性不足，是跨窗关联头的典型训练样本。",
        },
        "rotor_1_raw": {
            "adv": ["输出1/1，整段安全回退抑制了局部窗口的K=2过计数。", "参考IF可用于定量匹配，不完全依赖重构SNR。"],
            "lim": ["重构SNR为2.99 dB，参考IF误差仍受匹配与评估口径影响。", "当前结果主要依赖规则回退，而非所有窗口稳定识别为单分量。"],
            "verdict": "单分量计数稳定，仍需提升IF定位精度与统一评估器。",
        },
        "rotor_1_noisy_5db": {
            "adv": ["5 dB噪声下仍保持1/1，说明计数上界与持续性裁剪具备抗噪性。"],
            "lim": ["重构SNR降至0.71 dB，噪声下波形解释能力较弱。", "局部候选数量明显增加，仍依赖整段计数上界防止过计数。"],
            "verdict": "计数抗噪较好，但重构与IF精度仍有明显下降。",
        },
        "rotor_2_harmonic": {
            "adv": ["输出5/5，修正了早期K=6过计数，覆盖五阶谐波。", "物理循环数窗口让长记录不再被直接压缩为1024点。"],
            "lim": ["重构SNR仅1.37 dB，弱高阶分量的波形恢复有限。", "整段模型原始倾向K=6，当前正确结果仍依赖K=6置信门和联合裁剪。"],
            "verdict": "五阶计数达到目标，但高阶弱分量质量仍是下一步重点。",
        },
    }

    ordered = [
        "narwhal_pulse",
        "dolphin_fs3p",
        "orca_s2",
        "orca_s1",
        "orca_extra",
        "ribbon_seal",
        "rotor_1_raw",
        "rotor_1_noisy_5db",
        "rotor_2_harmonic",
    ]
    for name in ordered:
        spec = set2_specs[name]
        signal, fs = load_set2_signal(spec)
        if name in set2_v6:
            row = set2_v6[name]
            run_dir = REPO / f"stage2_iccd/runs/adaptive_set2_v6_gated_known/{name}"
            version = "冻结流程v6"
        else:
            row = set2_v2[name]
            run_dir = REPO / f"stage2_iccd/runs/adaptive_set2_v2/{name}"
            version = "探索性流程v2"
        if_hz = np.load(run_dir / "adaptive_if_hz.npy")
        recon = np.load(run_dir / "adaptive_reconstruction.npy")
        ref = row.get("reference_if") or {}
        records.append(
            {
                "group": "实测数据2",
                "name": name,
                "label": row["label_zh"],
                "signal": signal,
                "fs": fs,
                "physical_fs": fs,
                "duration": signal.size / fs,
                "if_hz": if_hz,
                "reconstruction": recon,
                "expected": row.get("expected_components"),
                "predicted": row.get("predicted_components"),
                "snr": row.get("reconstruction_snr_db"),
                "route": row.get("selected_output_mode"),
                "acmd": False,
                "reference_mae": ref.get("mae_hz"),
                "status": "validated" if name in set2_v6 else "exploratory",
                "source": spec.get("paper_reference", ""),
                "version": version,
                **set2_notes[name],
            }
        )

    radar_signal, radar_fs = load_radar_iq()
    radar_v1 = read_json(RADAR_V1_METRICS)
    radar_v2 = read_json(RADAR_V2_METRICS)
    records.append(
        {
            "group": "实测数据2",
            "name": "radar_iq",
            "label": "雷达微多普勒I/Q复信号",
            "signal": radar_signal,
            "fs": radar_fs,
            "physical_fs": radar_fs,
            "duration": radar_signal.size / radar_fs,
            "if_hz": np.load(REPO / "stage2_iccd/runs/signed_iq_radar_v2_identity/real_radar/signed_if_hz.npy"),
            "reconstruction": None,
            "expected": 3,
            "predicted": radar_v2["num_components"],
            "snr": None,
            "route": "I/Q双通道有符号IF网络v2",
            "acmd": False,
            "reference_mae": None,
            "status": "validated_without_point_gt",
            "source": "论文示例为三个旋转圆柱产生的3条交叠有符号微多普勒IF。",
            "version": "有符号I/Q网络v2",
            "adv": [
                "一次性输入I/Q并输出3/3条有符号IF，避免实部、虚部代理割裂相位信息。",
                f"P95帧间跳变量由{radar_v1.get('raw_p95_step_hz', 8.1756):.2f} Hz降至{radar_v2['stable_p95_step_hz']:.2f} Hz；二阶差分RMS降至{radar_v2['stable_second_difference_rms_hz']:.2f} Hz。",
            ],
            "lim": [
                "没有逐点有符号IF真值，当前只能用平滑度、范围与正负穿越作安全检查。",
                "交叉邻域仍有身份抖动和折线化；ACMD因复数雷达域准入限制未参与接管。",
            ],
            "verdict": "表示方式已正确升级，身份连续性明显改善，但交叉区仍需专门损失和真实标注。",
            "radar_metrics": radar_v2,
        }
    )
    return records


def choose_nperseg(n: int) -> int:
    if n >= 4096:
        return 512
    if n >= 1500:
        return 256
    if n >= 700:
        return 192
    return max(64, 2 ** int(math.floor(math.log2(max(n // 4, 32)))))


def plot_record(record: dict[str, Any], path: Path) -> None:
    signal = np.asarray(record["signal"])
    fs = float(record["fs"])
    duration = float(record["duration"])
    if_hz = np.asarray(record["if_hz"])
    recon = record.get("reconstruction")
    is_complex = np.iscomplexobj(signal)
    nperseg = min(choose_nperseg(signal.size), signal.size)
    noverlap = min(nperseg - 1, int(nperseg * 0.75))

    if is_complex:
        f, tt, z = stft(signal, fs=fs, nperseg=nperseg, noverlap=noverlap, boundary=None, return_onesided=False)
        order = np.argsort(f)
        f, z = f[order], z[order]
    else:
        f, tt, z = stft(np.asarray(signal, dtype=np.float64), fs=fs, nperseg=nperseg, noverlap=noverlap, boundary=None)
    mag = 20.0 * np.log10(np.maximum(np.abs(z), 1.0e-10))
    vmax = float(np.percentile(mag, 99.5))
    vmin = vmax - 48.0

    fig = plt.figure(figsize=(12.5, 6.2), dpi=190, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[0.78, 1.45], hspace=0.35)
    ax_t = fig.add_subplot(gs[0])
    ax_tf = fig.add_subplot(gs[1])
    t = np.arange(signal.size, dtype=np.float64) / fs

    if is_complex:
        scale = max(float(np.std(np.r_[signal.real, signal.imag])), 1.0e-9)
        ax_t.plot(t, signal.real / scale, color="#1C6FA8", lw=0.8, label="I通道（标准化）")
        ax_t.plot(t, signal.imag / scale, color="#E58B2A", lw=0.8, alpha=0.9, label="Q通道（标准化）")
    else:
        ax_t.plot(t, signal, color="#617386", lw=0.75, label="实测输入")
        if recon is not None:
            recon_arr = resample_1d(np.asarray(recon), signal.size)
            ax_t.plot(t, recon_arr, color="#E58B2A", lw=0.8, alpha=0.92, label="当前重构")
            ax_t.plot(t, signal - recon_arr, color="#C84A46", lw=0.55, alpha=0.6, label="残差")
    ax_t.set_xlim(0.0, duration)
    ax_t.set_ylabel("幅值")
    ax_t.set_xlabel("时间（s）")
    ax_t.grid(alpha=0.2, linewidth=0.5)
    ax_t.legend(loc="upper right", ncol=3, fontsize=8, framealpha=0.9)
    ax_t.set_title("时域：实测输入、当前重构与残差" if not is_complex else "时域：I/Q双通道波形", fontsize=11, color="#15375B")

    im = ax_tf.pcolormesh(tt, f, mag, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    if if_hz.ndim == 2 and if_hz.shape[0] > 0:
        t_if = np.linspace(0.0, duration, if_hz.shape[1])
        palette = ["#13A6C7", "#FF8A2A", "#4DBA66", "#E94B4B", "#7D65C1", "#8B5E3C"]
        for idx, curve in enumerate(if_hz):
            ax_tf.plot(t_if, curve, lw=1.35, ls="--", color=palette[idx % len(palette)], label=f"输出IF {idx + 1}")
        ax_tf.legend(loc="upper right", fontsize=7.5, ncol=min(3, if_hz.shape[0]), framealpha=0.88)
    else:
        ax_tf.text(0.5, 0.88, "当前安全门未输出可信IF", transform=ax_tf.transAxes, ha="center", va="center", fontsize=12, color="#C84A46", bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, edgecolor="#C84A46"))

    if is_complex:
        lim = max(35.0, min(fs / 2.0, float(np.nanmax(np.abs(if_hz))) * 1.55 if if_hz.size else 60.0))
        ax_tf.set_ylim(-lim, lim)
        ax_tf.set_ylabel("有符号频率（Hz）")
    else:
        nyq = fs / 2.0
        if record["name"] in {"gear_healthy", "gear_wear", "gear_spall"}:
            y_max = min(nyq, 100.0)
        elif record["name"] == "hydro_shutdown":
            y_max = min(nyq, 8.0)
        elif record["name"] == "rub_impact":
            y_max = min(nyq, 650.0)
        elif record["name"] == "bat_echo":
            y_max = nyq
        else:
            power = np.mean(np.abs(z) ** 2, axis=1)
            cumulative = np.cumsum(power) / max(float(np.sum(power)), 1.0e-12)
            energy_f = float(f[min(int(np.searchsorted(cumulative, 0.985)), len(f) - 1)])
            if_max = float(np.nanmax(if_hz)) if if_hz.size else 0.0
            y_max = min(nyq, max(energy_f * 1.10, if_max * 1.20, nyq * 0.18))
        ax_tf.set_ylim(0.0, max(y_max, 1.0))
        ax_tf.set_ylabel("频率（Hz）")
    ax_tf.set_xlim(0.0, duration)
    ax_tf.set_xlabel("时间（s）")
    ax_tf.set_title("时频图与当前输出IF叠加", fontsize=11, color="#15375B")
    cb = fig.colorbar(im, ax=ax_tf, pad=0.01, fraction=0.022)
    cb.set_label("幅值（dB）", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    for ax in (ax_t, ax_tf):
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#617386")
            spine.set_linewidth(0.7)

    k_text = f"K={record.get('predicted', '-')}"
    if record.get("expected") is not None:
        k_text += f" / 参考{record['expected']}"
    snr_text = "无重构SNR" if record.get("snr") is None else f"重构SNR={record['snr']:.2f} dB"
    if record.get("expected_label") is not None:
        k_text = f"K={record.get('predicted', '-')} / 参考{record['expected_label']}"
    fig.suptitle(f"{record['label']}｜{k_text}｜{snr_text}", fontsize=14, color="#15375B", y=0.985)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def wrap_lines(text: str, width: float, font: str, size: float) -> list[str]:
    lines: list[str] = []
    for raw in str(text).split("\n"):
        if not raw:
            lines.append("")
            continue
        current = ""
        for ch in raw:
            test = current + ch
            if current and pdfmetrics.stringWidth(test, font, size) > width:
                lines.append(current)
                current = ch
            else:
                current = test
        if current:
            lines.append(current)
    return lines


def draw_wrapped(c: canvas.Canvas, text: str, x: float, y: float, width: float, size: float = 10.0, leading: float | None = None, color: colors.Color = DARK, max_lines: int | None = None) -> float:
    leading = leading or size * 1.45
    lines = wrap_lines(text, width, PDF_FONT, size)
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines:
            lines[-1] = lines[-1][:-1] + "…"
    c.setFont(PDF_FONT, size)
    c.setFillColor(color)
    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def draw_bullets(c: canvas.Canvas, items: list[str], x: float, y: float, width: float, size: float = 9.1, color: colors.Color = DARK) -> float:
    for item in items:
        c.setFillColor(color)
        c.circle(x + 3, y + 3, 2.1, fill=1, stroke=0)
        y = draw_wrapped(c, item, x + 12, y, width - 12, size=size, leading=size * 1.42, color=color)
        y -= 5
    return y


def draw_header(c: canvas.Canvas, title: str, subtitle: str, page_no: int, section: str = "实测验证") -> None:
    c.setFillColor(NAVY)
    c.rect(0, PAGE_H - 55, PAGE_W, 55, fill=1, stroke=0)
    c.setFont(PDF_FONT, 19)
    c.setFillColor(colors.white)
    c.drawString(30, PAGE_H - 34, title)
    c.setFont(PDF_FONT, 9)
    c.setFillColor(colors.HexColor("#DDEAF4"))
    c.drawRightString(PAGE_W - 30, PAGE_H - 32, subtitle)
    c.setStrokeColor(colors.HexColor("#D9E2EA"))
    c.line(28, 28, PAGE_W - 28, 28)
    c.setFont(PDF_FONT, 8)
    c.setFillColor(MID)
    c.drawString(30, 14, f"ICCD-神经网络-ACMD阶段性成果｜{section}")
    c.drawRightString(PAGE_W - 30, 14, f"第 {page_no} 页")


def draw_section_box(c: canvas.Canvas, title: str, x: float, y: float, w: float, h: float, fill: colors.Color, title_color: colors.Color = NAVY) -> None:
    c.setFillColor(fill)
    c.roundRect(x, y, w, h, 7, fill=1, stroke=0)
    c.setFont(PDF_FONT, 11)
    c.setFillColor(title_color)
    c.drawString(x + 13, y + h - 22, title)


def draw_cover(c: canvas.Canvas, page_no: int) -> None:
    c.setFillColor(NAVY)
    c.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    c.setFillColor(BLUE)
    c.circle(PAGE_W - 85, PAGE_H - 75, 120, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#0E2944"))
    c.circle(PAGE_W - 15, 60, 160, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont(PDF_FONT, 28)
    c.drawString(58, PAGE_H - 150, "实测数据逐项验证与优缺点报告")
    c.setFont(PDF_FONT, 16)
    c.setFillColor(colors.HexColor("#DCEAF4"))
    c.drawString(60, PAGE_H - 190, "现有ICCD-神经网络-受门控ACMD成果")
    c.setStrokeColor(ORANGE)
    c.setLineWidth(4)
    c.line(60, PAGE_H - 215, 340, PAGE_H - 215)
    c.setFont(PDF_FONT, 12)
    c.setFillColor(colors.white)
    c.drawString(60, PAGE_H - 270, "覆盖范围")
    cover_items = [
        "实测数据1：6项机械、声学与水轮机记录",
        "实测数据2：9项实值记录 + 1项复数雷达I/Q记录",
        "每项包含时域图、时频图、IF/重构结果、优势与缺点",
        "所有失败、拒识和物理越界均保留，不筛除负面案例",
    ]
    y = PAGE_H - 300
    for item in cover_items:
        c.setFillColor(ORANGE)
        c.circle(66, y + 3, 2.5, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(PDF_FONT, 11)
        c.drawString(78, y, item)
        y -= 28
    c.setFont(PDF_FONT, 10)
    c.setFillColor(colors.HexColor("#C8D8E6"))
    c.drawString(60, 55, "生成日期：2026-07-31｜评估依据：当前项目冻结输出与本地验证记录")
    c.drawRightString(PAGE_W - 45, 25, f"第 {page_no} 页")
    c.showPage()


def draw_protocol_page(c: canvas.Canvas, page_no: int) -> None:
    draw_header(c, "评估口径与阅读说明", "先区分“重构好”与“IF正确”", page_no)
    boxes = [
        ("K（活动分量数）", "输出轨迹数量。仅当论文或随附结果提供参考K时，才能评价“计数正确”。未知K样本只报告候选数量或拒识状态。", 30, 365, 245, 135, PALE_BLUE),
        ("重构SNR（代理指标）", "SNR = 10 log10( ||x||^2 / ||x-xhat||^2 )。数值越高表示时域重构越接近输入，但不能单独证明每条IF身份正确。", 297, 365, 245, 135, PALE_GREEN),
        ("IF（瞬时频率轨迹）", "时频图上的虚线。需要同时满足频率范围、连续性、身份稳定性与物理可实现性；超过奈奎斯特频率属于硬错误。", 564, 365, 245, 135, PALE_ORANGE),
    ]
    for title, body, x, y, w, h, fill in boxes:
        draw_section_box(c, title, x, y, w, h, fill)
        draw_wrapped(c, body, x + 13, y + h - 45, w - 26, size=9.2, leading=14)

    draw_section_box(c, "本报告使用的结果版本", 30, 176, 379, 160, LIGHT)
    y = 305
    y = draw_bullets(c, [
        "实测数据1：real_signal_validation_v2_1to6，含统一ICCD安全门与受门控ACMD。",
        "实测数据2已知K：adaptive_set2_v6_gated_known，采用频率循环数自适应入口与联合裁剪。",
        "无已知K声学片段：保留adaptive_set2_v2探索性输出，并明确标注未参与当前阈值冻结。",
        "雷达：signed_iq_radar_v2_identity，直接使用I/Q与有符号IF。",
    ], 45, y, 350, size=9.1)

    draw_section_box(c, "结论强度分级", 432, 176, 377, 160, LIGHT)
    y = 305
    y = draw_bullets(c, [
        "已验证：参考K一致，且结果通过当前安全门。",
        "部分有效：重构或主要脊线有效，但存在漏计、过计或物理越界。",
        "探索性：无参考K，只能作为候选解释，不报告准确率。",
        "拒识：系统未找到足够证据；优点是避免幻觉，缺点是任务未完成。",
    ], 447, y, 348, size=9.1)
    c.showPage()


def draw_summary_table(c: canvas.Canvas, records: list[dict[str, Any]], group: str, page_no: int) -> None:
    subset = [r for r in records if r["group"] == group]
    draw_header(c, f"{group}：逐项结果总览", f"共 {len(subset)} 项", page_no, section=group)
    x0, y_top = 30, PAGE_H - 88
    widths = [142, 62, 68, 80, 92, 305]
    headers = ["数据", "参考K", "输出K", "重构SNR", "结果等级", "关键结论"]
    row_h = 41 if len(subset) <= 7 else 37
    c.setFillColor(NAVY)
    c.rect(x0, y_top - 28, sum(widths), 28, fill=1, stroke=0)
    x = x0
    c.setFont(PDF_FONT, 9.2)
    c.setFillColor(colors.white)
    for h, w in zip(headers, widths):
        c.drawCentredString(x + w / 2, y_top - 19, h)
        x += w
    y = y_top - 28
    for idx, r in enumerate(subset):
        y -= row_h
        c.setFillColor(colors.white if idx % 2 == 0 else LIGHT)
        c.rect(x0, y, sum(widths), row_h, fill=1, stroke=0)
        c.setStrokeColor(colors.HexColor("#D6DEE5"))
        c.line(x0, y, x0 + sum(widths), y)
        values = [
            r["label"],
            r.get("expected_label", "未知" if r.get("expected") is None else str(r.get("expected"))),
            str(r.get("predicted", "-")),
            "-" if r.get("snr") is None else f"{r['snr']:.2f} dB",
            "探索/拒识" if r.get("status") == "exploratory" else "部分有效" if r.get("status") == "partial" else "结构已验证" if r.get("status") == "validated_without_point_gt" else "已验证",
            r["verdict"],
        ]
        x = x0
        for col, (value, w) in enumerate(zip(values, widths)):
            if col == 5:
                draw_wrapped(c, value, x + 8, y + row_h - 14, w - 16, size=7.6, leading=10.5, max_lines=3)
            else:
                c.setFillColor(DARK)
                c.setFont(PDF_FONT, 8.2)
                c.drawCentredString(x + w / 2, y + row_h / 2 - 3, value)
            x += w

    note_y = max(60, y - 42)
    c.setFillColor(PALE_ORANGE)
    c.roundRect(30, note_y, PAGE_W - 60, 30, 6, fill=1, stroke=0)
    c.setFillColor(DARK)
    c.setFont(PDF_FONT, 8.7)
    note = "说明：不同版本的重构SNR评估器与归一化口径并非完全一致；本表用于同一记录、同一输出版本内解释，不用于跨论文绝对排名。"
    c.drawString(42, note_y + 10, note)
    c.showPage()


def draw_record_page(c: canvas.Canvas, record: dict[str, Any], figure_path: Path, page_no: int, index: int, total: int) -> None:
    draw_header(c, f"{record['label']}：结果、优势与缺点", f"{record['group']}｜第 {index}/{total} 项", page_no, section=record["group"])
    img_x, img_y, img_w, img_h = 28, 74, 535, 446
    c.setFillColor(colors.white)
    c.roundRect(img_x, img_y, img_w, img_h, 7, fill=1, stroke=0)
    image = ImageReader(str(figure_path))
    iw, ih = image.getSize()
    scale = min(img_w / iw, img_h / ih)
    dw, dh = iw * scale, ih * scale
    c.drawImage(image, img_x + (img_w - dw) / 2, img_y + (img_h - dh) / 2, width=dw, height=dh, preserveAspectRatio=True, mask="auto")

    sx, sw = 580, PAGE_W - 610
    status_fill = PALE_GREEN if record.get("status") not in {"partial", "exploratory"} else PALE_ORANGE if record.get("status") == "partial" else PALE_RED
    c.setFillColor(status_fill)
    c.roundRect(sx, 446, sw, 74, 7, fill=1, stroke=0)
    c.setFillColor(NAVY)
    c.setFont(PDF_FONT, 11)
    c.drawString(sx + 13, 498, "核心指标")
    c.setFont(PDF_FONT, 9.1)
    expected = record.get("expected_label", "未知" if record.get("expected") is None else str(record.get("expected")))
    c.setFillColor(DARK)
    c.drawString(sx + 13, 478, f"参考K / 输出K：{expected} / {record.get('predicted', '-')}")
    snr = "不适用" if record.get("snr") is None else f"{record['snr']:.2f} dB"
    c.drawString(sx + 13, 461, f"重构SNR：{snr}")

    draw_section_box(c, "优势", sx, 318, sw, 112, PALE_GREEN, title_color=GREEN)
    draw_bullets(c, record["adv"], sx + 12, 393, sw - 24, size=8.4, color=DARK)

    draw_section_box(c, "缺点与风险", sx, 176, sw, 128, PALE_RED, title_color=RED)
    draw_bullets(c, record["lim"], sx + 12, 271, sw - 24, size=8.35, color=DARK)

    draw_section_box(c, "当前结论", sx, 74, sw, 88, PALE_BLUE, title_color=BLUE)
    draw_wrapped(c, record["verdict"], sx + 13, 128, sw - 26, size=8.8, leading=13, color=DARK, max_lines=4)
    c.showPage()


def draw_synthesis_page(c: canvas.Canvas, page_no: int) -> None:
    draw_header(c, "跨数据综合判断", "当前优势、主要短板与正确使用方式", page_no)
    draw_section_box(c, "当前已经形成的优势", 30, 305, 374, 215, PALE_GREEN, title_color=GREEN)
    draw_bullets(c, [
        "从固定1024点压缩转为按物理频率循环数选择窗口，长记录与高频声学不再共享错误时间尺度。",
        "跨窗匹配、持续性、谱能量与残差收益联合裁剪，已使第二组已知K记录达到5/5计数一致。",
        "active-count支持K=1-6并具备域外拒识；系统在证据不足时允许K=0。",
        "雷达由实值代理升级为I/Q双通道有符号IF，正负频率与相位关系被保留。",
        "ACMD只作为受门控候选；目前仅在碰摩记录接管，避免无条件串联造成整体退化。",
    ], 45, 482, 344, size=9.0)

    draw_section_box(c, "当前尚未解决的缺点", 434, 305, 375, 215, PALE_RED, title_color=RED)
    draw_bullets(c, [
        "active-count在独立合成盲测中的总体精确率约49.1%，K=2-5仍明显混淆；实测5/5不能代表未知分布泛化率。",
        "健康齿轮仅识别1/5，磨损齿轮为5/6，说明弱高阶分量仍是主要瓶颈。",
        "部分声学轨迹台阶化、碎片化；蝙蝠结果出现超奈奎斯特物理越界。",
        "雷达交叉邻域身份仍有抖动，且缺少逐点真值；平滑不等同于身份完全正确。",
        "重构SNR是代理指标，不同评估器口径存在差异，不能替代IF标注。",
    ], 449, 482, 345, size=8.9)

    c.setFillColor(NAVY)
    c.roundRect(30, 86, 779, 182, 9, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont(PDF_FONT, 15)
    c.drawString(50, 237, "推荐的最终组合方式")
    steps = [
        ("1", "自适应入口", "先按TFR估计频带与循环数，选择窗口/滤波器组。"),
        ("2", "网络主干", "active-count + 场景专家给出候选IF与置信度。"),
        ("3", "跨窗融合", "身份匹配、持续性、谱能量、残差收益联合裁剪。"),
        ("4", "ACMD精修", "仅在领域准入、全记录收益、脊线一致性和粗糙度同时通过时接管。"),
        ("5", "安全回退", "任何候选退化均回退到更稳定的网络/整段输出，并保留拒识。"),
    ]
    x = 50
    for num, title, body in steps:
        c.setFillColor(ORANGE)
        c.circle(x + 14, 190, 14, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(PDF_FONT, 11)
        c.drawCentredString(x + 14, 186, num)
        c.setFont(PDF_FONT, 10)
        c.drawString(x + 34, 201, title)
        draw_wrapped(c, body, x + 34, 180, 110, size=7.7, leading=10.5, color=colors.HexColor("#DCEAF4"), max_lines=5)
        x += 151
    c.showPage()


def draw_next_steps_page(c: canvas.Canvas, page_no: int) -> None:
    draw_header(c, "下一步优化与第三组盲测要求", "冻结当前阈值后验证真正泛化", page_no)
    priorities = [
        ("P1", "计数混淆", "对K=2-5做分层混淆驱动采样，强化弱分量、近频、交叉、五阶谐波与域外拒识；K=1、K=6继续由通用模型守门。"),
        ("P1", "齿轮弱阶次", "引入少量真实转速/阶次脊线标注，联合学习分量存在概率与IF位置；健康齿轮和磨损第六分量作为必测样本。"),
        ("P1", "雷达身份", "加入交叉邻域身份损失、共轭一致性与二阶平滑损失；扩大真实I/Q微调数据，禁止再用实部/虚部代理替代。"),
        ("P2", "跨窗轨迹", "把规则匈牙利匹配升级为可学习轨迹关联头，同时保留当前规则作为安全回退。"),
        ("P2", "ACMD分领域", "声学、机械、雷达分别训练准入与精修器；硬保留全记录收益、最差窗口、脊线一致性和粗糙度门。"),
        ("P2", "评估标准", "统一信号归一化与SNR评估器；新增奈奎斯特硬约束、IF覆盖率、身份交换数、轨迹粗糙度与拒识精度。"),
    ]
    y = 490
    for idx, (priority, title, body) in enumerate(priorities):
        fill = PALE_RED if priority == "P1" else PALE_BLUE
        accent = RED if priority == "P1" else BLUE
        c.setFillColor(fill)
        c.roundRect(35, y - 55, 772, 61, 7, fill=1, stroke=0)
        c.setFillColor(accent)
        c.roundRect(48, y - 35, 48, 28, 6, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(PDF_FONT, 10)
        c.drawCentredString(72, y - 26, priority)
        c.setFillColor(NAVY)
        c.setFont(PDF_FONT, 11)
        c.drawString(110, y - 18, title)
        draw_wrapped(c, body, 110, y - 36, 680, size=8.4, leading=11.5, max_lines=2)
        y -= 65

    c.setFillColor(NAVY)
    c.roundRect(35, 38, 772, 54, 7, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont(PDF_FONT, 10)
    c.drawString(50, 70, "第三组盲测原则：先登记文件哈希、采样率和通道定义；首次推理只读保存；解封标签后一次性报告全部样本；任何调参必须另建版本。")
    c.drawString(50, 52, "最低目标：±1计数准确率≥80%；单转子不得K≥3；雷达必须输出有符号IF；ACMD仅在完整安全门通过后接管。")
    c.showPage()


def draw_sources_page(c: canvas.Canvas, page_no: int) -> None:
    draw_header(c, "数据与结果来源", "本地项目文件，未使用外部网页数据", page_no, section="附录")
    sources = [
        "实测数据1配置：stage2_iccd/configs/real_signal_validation.json",
        "实测数据1最终结果：stage2_iccd/runs/real_signal_validation_v2_1to6/summary.json",
        "实测数据2配置：stage2_iccd/configs/real_signal_set2_validation.json",
        "无标签声学探索结果：stage2_iccd/runs/adaptive_set2_v2/summary.json",
        "实测数据2已知K冻结结果：stage2_iccd/runs/adaptive_set2_v6_gated_known/summary.json",
        "雷达I/Q v1/v2指标：stage2_iccd/runs/signed_iq_radar_v1 与 signed_iq_radar_v2_identity",
        "阶段总结：stage2_iccd/reports/五项优化实施与实测验证_20260730.md",
        "盲测总结：stage2_iccd/reports/active与雷达身份优化_盲测总结_20260730.md",
        "原始数据：实测数据/ 与 实测数据2/ 文件夹中的MAT、TXT及随附论文/脚本。",
    ]
    c.setFillColor(LIGHT)
    c.roundRect(45, 170, 747, 350, 10, fill=1, stroke=0)
    y = 480
    for idx, item in enumerate(sources, 1):
        c.setFillColor(BLUE)
        c.circle(69, y + 2, 11, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(PDF_FONT, 8.5)
        c.drawCentredString(69, y - 1, str(idx))
        y = draw_wrapped(c, item, 92, y, 670, size=10.0, leading=14, color=DARK)
        y -= 13
    c.setFillColor(PALE_ORANGE)
    c.roundRect(45, 73, 747, 70, 8, fill=1, stroke=0)
    c.setFillColor(RED)
    c.setFont(PDF_FONT, 10.5)
    c.drawString(60, 119, "重要限制")
    draw_wrapped(c, "本报告中的“参考K”来自论文说明或随附结果；除水轮机与转子部分记录外，多数数据缺少逐点IF真值。故报告结论分为计数、重构与轨迹物理合理性三个层级，不把任何单一指标等同于完整正确。", 60, 99, 715, size=9.1, leading=13)
    c.showPage()


def build_pdf(records: list[dict[str, Any]], figures: dict[str, Path]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUTPUT_PDF), pagesize=landscape(A4), pageCompression=1)
    c.setTitle("实测数据逐项验证与优缺点报告")
    c.setAuthor("ICCD-神经网络-ACMD项目")
    page = 1
    draw_cover(c, page); page += 1
    draw_protocol_page(c, page); page += 1
    draw_summary_table(c, records, "实测数据1", page); page += 1
    draw_summary_table(c, records, "实测数据2", page); page += 1
    total = len(records)
    for idx, record in enumerate(records, 1):
        draw_record_page(c, record, figures[record["name"]], page, idx, total)
        page += 1
    draw_synthesis_page(c, page); page += 1
    draw_next_steps_page(c, page); page += 1
    draw_sources_page(c, page)
    c.save()
    return OUTPUT_PDF


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    records = build_records()
    figures: dict[str, Path] = {}
    for record in records:
        path = FIG_DIR / f"{record['name']}.png"
        plot_record(record, path)
        figures[record["name"]] = path
    output = build_pdf(records, figures)
    print(json.dumps({"output": str(output), "record_count": len(records), "page_count": len(records) + 7}, ensure_ascii=False))


if __name__ == "__main__":
    main()
