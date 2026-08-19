from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "acmd_safety_selector_summary.pdf"


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def table(data: list[list[str]], widths: list[float] | None = None) -> Table:
    tbl = Table(data, colWidths=widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "MicrosoftYaHei"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9EEF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1F2937")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def build() -> None:
    pdfmetrics.registerFont(TTFont("MicrosoftYaHei", r"C:\Windows\Fonts\msyh.ttc"))
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCN",
        parent=styles["Title"],
        fontName="MicrosoftYaHei",
        fontSize=18,
        leading=24,
        spaceAfter=8,
    )
    h2 = ParagraphStyle(
        "H2CN",
        parent=styles["Heading2"],
        fontName="MicrosoftYaHei",
        fontSize=12.5,
        leading=17,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=8,
        spaceAfter=5,
    )
    body = ParagraphStyle(
        "BodyCN",
        parent=styles["BodyText"],
        fontName="MicrosoftYaHei",
        fontSize=9.5,
        leading=14,
        spaceAfter=5,
    )
    small = ParagraphStyle(
        "SmallCN",
        parent=body,
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155"),
    )

    story = [
        p("ACMD Safety Selector 优化总结", title),
        p("更新时间：2026-07-24", small),
        p("1. 本轮目标", h2),
        p(
            "本轮不是继续把 ACMD 做成默认主分支，而是把 initial、physics ACMD、gated ACMD 放进受控候选选择框架。核心目标是避免 near_parallel、crossing、local_jump 中因身份交换或跳变拖尾造成的后续 ICCD 分解风险。",
            body,
        ),
        p("2. Safety Score", h2),
        p(
            "新 oracle 不只看 IF MAE，而是使用 safety_score = IF_MAE + 0.75 * identity_excess + 0.25 * jump_band_mae + 0.75 * small_gap_identity_risk。identity_excess 用来识别候选是否靠交换分量降低 MAE；jump_band_mae 用来保护 local_jump；small_gap_identity_risk 用来保护 crossing 和 near_parallel。",
            body,
        ),
        p("3. 代码改动", h2),
        p(
            "已更新 export_acmd_candidates.py、train_acmd_selector.py、eval_acmd_selector.py、train_acmd_unrolled.py。新增 safety oracle 字段、混合 CSV 训练、safety regret 训练目标、独立按场景评估，以及 stress 数据生成参数。",
            body,
        ),
        p("4. 数据集", h2),
        table(
            [
                ["数据集", "样本规模", "作用"],
                ["normal", "160 每类，共 1280", "常规仿真分布"],
                ["hard-mined", "160 每类，共 1280", "放大 near_parallel/crossing/local_jump 失败样本"],
                ["stress", "80 每类，共 640", "低 SNR、复杂噪声、强跳变和复杂正弦调频"],
            ],
            [35 * mm, 42 * mm, 95 * mm],
        ),
        p("5. 混合验证结果", h2),
        table(
            [
                ["指标", "数值"],
                ["accuracy", "0.879"],
                ["gated ACMD MAE", "3.968 Hz"],
                ["selected MAE", "3.961 Hz"],
                ["guarded@0.95 MAE", "3.959 Hz"],
                ["oracle MAE", "3.933 Hz"],
                ["gated safety cost", "4.107"],
                ["guarded@0.95 safety cost", "4.098"],
                ["oracle safety cost", "4.072"],
            ],
            [60 * mm, 45 * mm],
        ),
        p("6. 独立 Overall 评估", h2),
        table(
            [
                ["数据", "阈值", "gated", "selected", "guarded", "oracle", "gated cost", "guarded cost"],
                ["normal", "0.95", "3.914", "3.906", "3.907", "3.893", "4.050", "4.043"],
                ["normal", "0.80", "3.914", "3.906", "3.904", "3.893", "4.050", "4.039"],
                ["hard", "0.95", "4.050", "4.009", "4.028", "3.982", "4.191", "4.169"],
                ["hard", "0.50", "4.050", "4.009", "4.010", "3.982", "4.191", "4.151"],
                ["stress", "0.95", "3.998", "3.992", "3.993", "3.969", "4.136", "4.131"],
                ["stress", "0.80", "3.998", "3.992", "3.988", "3.969", "4.136", "4.126"],
            ],
            [22 * mm, 16 * mm, 20 * mm, 20 * mm, 20 * mm, 20 * mm, 24 * mm, 26 * mm],
        ),
        p("7. 难场景结论", h2),
        table(
            [
                ["数据", "场景", "gated", "guarded@0.8", "selected", "oracle", "结论"],
                ["normal", "crossing", "3.835", "3.835", "3.835", "3.832", "未破坏 crossing"],
                ["normal", "near_parallel", "4.440", "4.376", "4.396", "4.338", "有明显改善"],
                ["normal", "local_jump", "3.816", "3.814", "3.813", "3.806", "小幅改善"],
                ["hard", "near_parallel", "5.064", "4.835", "4.760", "4.623", "大幅改善但仍是短板"],
                ["hard", "local_jump", "3.920", "3.912", "3.904", "3.883", "有改善"],
                ["stress", "near_parallel", "4.334", "4.288", "4.292", "4.233", "有改善"],
                ["stress", "local_jump", "3.932", "3.923", "3.917", "3.909", "有改善"],
                ["stress", "sinusoidal_fm", "3.929", "3.929", "3.929", "3.896", "仍未抓住 physics 更优样本"],
            ],
            [19 * mm, 28 * mm, 18 * mm, 24 * mm, 21 * mm, 18 * mm, 48 * mm],
        ),
        p("8. 结论与下一步", h2),
        p(
            "当前 safety selector 已达到可作为受控候选选择器继续集成的水平。推荐常规推理使用 guarded@0.8，hard/离线诊断使用 0.5 或 direct selected。它已经能在 normal、hard、stress 三类数据上优于永远 gated ACMD，并且没有破坏 crossing。",
            body,
        ),
        p(
            "仍需继续优化 near_parallel、stress sinusoidal_fm 和 crossing 中少量 physics 更优样本。下一步建议加入 peak-ridge separation、周期曲率一致性、Stage1 heatmap 互相关偏移等特征，然后再把 selector 以 use_acmd_selector 开关形式接入 P2.5 pipeline，默认先关闭。",
            body,
        ),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )
    doc.build(story)
    print(OUT)


if __name__ == "__main__":
    build()
