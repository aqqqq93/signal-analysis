from __future__ import annotations

from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


REPO = Path(__file__).resolve().parents[2]
SLIDE_DIR = REPO / "stage2_iccd/reports/ACMD加入至当前阶段成果汇报_20260731"
OUTPUT = REPO / "stage2_iccd/reports/ACMD加入至当前阶段成果汇报_配套讲解文稿_20260801.docx"

FONT = "Microsoft YaHei"
MATH_FONT = "Cambria Math"
NAVY = "173B5E"
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
INK = "243444"
GRAY = "5E6B78"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
LIGHT_GREEN = "EAF4EE"
LIGHT_RED = "FBEDEC"
LIGHT_ORANGE = "FFF3E4"
GREEN = "2F7D55"
RED = "A63D3D"
ORANGE = "C8751A"
WHITE = "FFFFFF"
CONTENT_TWIPS = 9740


SLIDES = [
    {
        "number": 1,
        "title": "ACMD融入神经网络ICCD后的阶段性成果",
        "time": "约50秒",
        "purpose": "用一句话建立全场主线：ACMD不是替代主干，而是受门控的局部物理精修候选。",
        "redline": "不要说“ACMD提升了所有实测信号”，也不要把齿轮改进归因于ACMD。",
        "script": [
            "各位老师好，本次汇报主要介绍ACMD加入神经网络ICCD系统以后，我们从早期直接串联，到现在形成受门控、安全可回退方案的完整过程。先给出本次汇报最核心的结论：ACMD没有替代神经网络，也没有替代ICCD。神经网络仍然负责识别全局瞬时频率形态、判断有效分量数并完成专家路由；ICCD负责依据瞬时频率进行解调、低通、分量重构和残差评价；ACMD只在网络给出的初始瞬时频率附近做局部物理校正。",
            "在当前系统中，ACMD只有同时满足领域匹配、局部窗口有收益、最差窗口不明显退化、全记录有净收益，以及轨迹身份和粗糙度合理等条件时，才允许修改最终结果。如果条件不足，系统会保留原网络或ICCD结果。因此，本阶段的主要成果并不是简单地把一个传统算法接到网络后面，而是建立了候选生成、风险评价和安全回退机制。",
            "下面我将依次说明三类内容：第一，为什么要把ACMD接入神经网络ICCD；第二，早期实验暴露了哪些问题，我们怎样逐步把它安全化；第三，两组实测数据上已经达到什么效果、还存在哪些缺点，以及下一阶段怎样进行独立盲测。",
        ],
        "pointing": "先指标题中的“受门控候选”，再指下方职责分工句。开场时不要立即进入公式，先把系统定位讲清楚。",
        "transition": "明确了总体定位以后，下一页先把神经网络、ICCD和ACMD三者的职责拆开。",
        "qa": [
            ("为什么还要加入ACMD？神经网络不能直接把IF预测准吗？", "神经网络擅长学习全局形态和复杂场景分布，但对局部相位偏差、低能量区和跨域样本可能存在系统误差。ACMD利用解调包络的相位变化给出局部物理校正，能够补偿靠近初值的小偏差。它的价值是提供不同归纳偏置的候选，而不是取代网络。"),
            ("为什么不直接采用“网络+ACMD”串联？", "因为ACMD依赖初始IF和领域条件。初值错误、近频粘连、交叉或突跳场景下，ACMD可能降低逐点误差，却破坏物理身份或使全记录重构退化。因此必须并联生成候选，再由安全门选择。"),
        ],
    },
    {
        "number": 2,
        "title": "ACMD的价值在于局部精修，而不是替代网络主干",
        "time": "约1分20秒",
        "purpose": "讲清三类模块的输入、输出和评价责任，并提出三个研究问题。",
        "redline": "不要把ICCD和ACMD说成同一个算法；ICCD是统一重构评价主干，ACMD是局部校正候选。",
        "script": [
            "这一页把系统拆成三个层次。左侧是神经网络。它从时频表示中学习全局轨迹形态，预测active-count，也就是当前记录中有效分量的数量K，并根据场景选择多项式、正弦、交叉、突跳或多分量专家。它解决的是全局识别与路由问题。",
            "中间是可微ICCD。给定一组候选IF以后，ICCD对每条IF进行解调和低通，得到对应的调幅包络与重构分量，然后计算原信号与重构信号之间的残差。由于所有候选都要经过同一ICCD和同一评估器，所以它提供了统一、相对公平的收益比较口径。这里的关键是，ICCD不仅输出重构，还承担候选评价的公共底座。",
            "右侧是ACMD候选。ACMD不负责从零发现全部分量，而是在已有IF附近，根据解调复包络的相位旋转估计局部频率偏差。它主要回答三个问题：第一，能否降低网络初始IF的局部偏差；第二，精修以后是否仍然保持同一物理分量的身份，尤其是在近频和交叉处；第三，面对未知实测信号，系统能否判断什么时候应该接管，什么时候应该拒绝。",
            "因此三者的关系可以概括为：网络提出全局解释，ICCD把解释转换为可重构、可评价的物理结果，ACMD再提供局部物理修正候选，最后由安全门决定是否采用。",
        ],
        "pointing": "从左向右依次指“神经网络—可微ICCD—ACMD候选”，讲到三个研究问题时移到下方红色区域。",
        "transition": "ACMD如何从包络中得到局部频率校正，下一页用公式说明。",
        "qa": [
            ("ICCD和ACMD的本质区别是什么？", "在本项目中，ICCD是依据给定IF完成解调、低通、分量重构和残差评价的统一模块；ACMD则从解调复包络的相位变化估计局部频率修正。前者是重构与评价底座，后者是候选精修器。"),
            ("为什么一定要统一经过ICCD评价？", "如果不同候选使用不同分量数、不同重构容量或不同归一化方式，SNR收益不能公平比较。统一ICCD使候选在相同K、相同信号空间和相同评估器下比较，避免把容量差异误认为算法改进。"),
            ("active-count是什么？", "active-count是有效分量数K的预测模块。当前覆盖K=1到6，并增加域外拒识。它决定后续需要激活多少条IF槽位，是防止漏计和过计的第一道门。"),
        ],
    },
    {
        "number": 3,
        "title": "ACMD通过包络相位变化生成受限IF校正",
        "time": "约2分钟",
        "purpose": "逐一解释公式符号、物理意义和完整接入路径。",
        "redline": "不要把Δf直接说成真实IF；它是基于当前解调结果估计的局部残余频偏。",
        "script": [
            "这一页是ACMD接入的核心公式。首先，利用当前估计IF对信号解调并低通以后，得到复包络z(t)，写成a(t)加j乘b(t)。其中a(t)和b(t)分别是解调包络的实部和虚部。若当前IF完全正确，解调后的包络相位应相对平稳；若仍存在频率偏差，复包络会继续在复平面中旋转。",
            "局部频率校正Δf(t)来自包络相位的时间导数。相位可以写成atan2(b,a)，对时间求导后，分子为a乘b的导数减去b乘a的导数，代表复包络的瞬时旋转速度；分母为2π乘a平方加b平方，并加入epsilon。除以2π以后，把角频率换成Hz。epsilon用于低能量位置的数值保护，防止包络接近零时分母过小导致校正量发散。",
            "但是，当前系统不会把原始Δf全部写回IF。我们先对它进行平滑、裁剪或稳健化，得到带波浪号的Δf；然后用g(t)控制0到1之间的局部门控强度，用eta控制总体更新步长，再增加幅度很小的残差项r(t)。因此新的IF等于上一轮IF减去受门控的频率修正，再加小残差。这里的负号来自解调残余频率与当前载频估计之间的校正方向。",
            "完整路径是：网络给出初始IF，ICCD完成解调并得到复包络，ACMD估计局部校正，新的IF重新进入ICCD完成重构，最后比较重构收益、TFR脊线一致性、轨迹粗糙度和身份连续性。只有整条证据链都成立，更新后的IF才可能成为最终输出。",
        ],
        "pointing": "讲公式时按“z(t)—分子—分母—受限更新”四步指图。每个符号只解释一次；讲完后用下方接入路径重新串联。",
        "transition": "公式本身可以降低局部偏差，但早期实验发现，仅追求误差最小会产生新的身份问题。",
        "qa": [
            ("这个频率校正公式从哪里来？", "它来自复包络相位导数。若z=a+jb，则d arg(z)/dt=(a·db/dt-b·da/dt)/(a²+b²)。再除以2π即可得到Hz意义下的瞬时残余频率。"),
            ("epsilon取什么作用？会不会影响结果？", "epsilon主要在低包络能量处防止数值发散。能量充足时它相对a²+b²很小，对校正影响有限；低能量时则主动降低不可靠相位导数的幅值。具体数值是稳定性超参数，需要在固定验证集上冻结。"),
            ("g(t)、eta和r(t)分别是什么？", "g(t)是逐时刻门控强度，决定哪里允许更新；eta是全局步长，决定更新幅度；r(t)是小残差补偿，用于修正ACMD解析校正未覆盖的轻微系统偏差。三者共同限制更新，而不是让解析频偏无限制写回。"),
            ("这个模块是否完全可微？", "包络构造、相位导数形式和受限更新可按可微算子展开，用于训练或候选优化；但最终安全选择中包含硬阈值与回退，它属于推理阶段的安全决策，不要求整条部署链都端到端可微。"),
        ],
        "extras": [
            ("公式速记", [
                "z(t)=a(t)+jb(t)：当前IF解调后的复包络。",
                "Δf(t)：包络相位仍在旋转所对应的局部残余频偏。",
                "Δf~(t)：经过平滑、裁剪或稳健处理后的可用校正量。",
                "g(t)：局部是否允许ACMD更新；η：更新幅度；r(t)：小残差补偿。",
                "最终是否采用：不由公式单独决定，而由重构、脊线、粗糙度和身份共同决定。",
            ])
        ],
    },
    {
        "number": 4,
        "title": "只追求MAE会用身份交换换取表面精度",
        "time": "约1分50秒",
        "purpose": "通过反例说明为什么必须同时评价MAE、SNR和身份连续性。",
        "redline": "身份错误指标0.751是项目内部归一化风险指标，不是75.1%的分类错误率。",
        "script": [
            "早期实验给出了一个非常重要的反例。左侧柱状图是IF的平均绝对误差MAE，越低越好；右侧表格同时给出重构SNR和身份错误指标。可以看到，激进门控把MAE降到了2.62 Hz，同时把重构SNR提高到20.10 dB。如果只看这两个指标，它似乎是最好的方案。",
            "但它的身份错误指标上升到0.751，明显高于纯ACMD、平衡门控和强保护。这说明在两条轨迹接近或交叉时，算法可能交换两条轨迹的编号，用身份交换换取较低的逐点距离。换句话说，它在每个时刻都靠近某一条真值轨迹，却不能保证同一个输出通道始终对应同一个物理分量。对于故障诊断、阶次跟踪和雷达微多普勒，这种身份交换会破坏后续物理解释。",
            "另一端是强保护方案，身份错误只有0.047，但MAE为4.26 Hz，SNR为16.79 dB，说明它虽然稳定，却几乎放弃了有效精修。平衡门控则在精度和身份之间折中。由此我们把目标从单一MAE扩展为多目标：逐点IF误差要小，分量身份要连续，真实突跳不能被抹平，近频轨迹不能互相吸附，低能量区不能发散，同时全记录重构必须有净收益。",
            "这里还要强调，身份错误指标是项目内部用于比较方案的归一化风险量，越低越好，不应直接解读为百分比。它用于揭示单纯MAE看不到的轨迹交换问题。",
        ],
        "pointing": "先指激进门控的2.62和20.10，再指0.751；随后指强保护0.047，最后落到下方四类困难场景。",
        "transition": "正是因为这个矛盾，后续ACMD从直接串联逐步演化为多候选和五重安全门。",
        "qa": [
            ("MAE已经做了最优匹配，为什么还会有身份错误？", "逐时刻或整段最优排列可以降低位置误差，但如果输出轨迹在交叉处交换编号，逐点距离仍可能很小。身份指标额外评价同一输出通道跨时间是否保持同一物理分量。"),
            ("身份错误0.751表示什么？", "它是项目内部归一化身份不一致风险，越低越好，用于方案间相对比较。它不是75.1%的分类错误率，也没有直接物理单位。"),
            ("为什么真实突跳也要保护？", "局部突跳可能来自真实事件，例如冲击或局部故障。过强平滑会把突跳抹平，使曲线好看但丢失诊断信息。因此系统对突跳邻域单独加权，并使用跳变掩膜区分噪声尖峰与持续结构变化。"),
        ],
    },
    {
        "number": 5,
        "title": "ACMD已由串联模块演化为受门控候选",
        "time": "约1分30秒",
        "purpose": "说明安全化演进以及五重准入的逻辑顺序。",
        "redline": "回退不是失败处理，而是系统正式定义的一种安全输出。",
        "script": [
            "这张科研图概括了ACMD的安全化演进。最初我们尝试纯物理更新，也就是把ACMD修正直接写回网络IF。随后发现不同场景对更新强度的要求不同，于是加入门控和小残差，只在局部证据充分时更新。",
            "接下来针对三类典型困难场景分别增加保护。对于近频分量，增加最小间隔和脊线支持约束，防止两条轨迹互相吸附；对于交叉场景，增加身份连续性检查，比较交叉前后的速度、趋势和整轨排列；对于局部突跳，增加事件掩膜，防止把真实边界当作噪声平滑掉。",
            "随后系统从单一路径改成三路候选：保留原网络或ICCD结果、纯ACMD结果以及门控ACMD结果。Safety Selector不再假设某一路始终最好，而是根据风险代价选择。进入真实数据以后，还要通过五组安全条件：第一是领域准入，确认当前信号属于该ACMD精修器支持的领域；第二是局部窗口平均收益；第三是最差窗口不能明显退化；第四是全记录必须有净收益；第五是脊线一致性、IF粗糙度和身份漂移必须同时合理。",
            "任何关键条件不满足，系统都回退到更稳定的网络或ICCD结果。因此，回退不是事后补救，而是算法正式定义的安全输出。在未知实测数据上，能够拒绝一次看似有收益但物理不可靠的ACMD候选，本身就是正确行为。",
        ],
        "pointing": "沿图中时间方向讲演进；讲到五重安全门时按顺序数出五组条件，最后指底部“回退”。",
        "transition": "安全化以后，需要回答它在独立合成场景中是否仍有稳定收益，下一页给出定量结果。",
        "qa": [
            ("五重安全门是不是人为规则太多？", "当前阶段规则承担可解释安全边界：领域、局部、最差窗口、全记录和身份分别覆盖不同失败模式。未来可把部分规则学习化，但必须保留硬回退，以避免学习选择器在域外数据上失控。"),
            ("为什么最差窗口也要看？", "平均收益可能掩盖局部严重退化。例如九个窗口略有提升、一个交叉窗口身份完全崩溃，平均值仍可能为正。最差窗口门用于保护局部关键事件。"),
            ("为什么雷达ACMD候选有收益仍被拒绝？", "雷达是复数I/Q域，实部代理的局部SNR收益不能证明复数域有符号IF正确。领域准入门优先于数值收益，因此拒绝实部代理接管是符合设计的。"),
        ],
    },
    {
        "number": 6,
        "title": "合成验证表明：小幅增益可复现，但必须场景化选择",
        "time": "约1分40秒",
        "purpose": "量化平衡门控与Safety Selector的收益，并解释安全代价各项含义。",
        "redline": "不要把0.16 Hz和0.26 dB的小幅提升夸大成显著突破；重点是可重复和有回退。",
        "script": [
            "在合成验证中，平衡门控版本把综合IF MAE从4.02 Hz降低到3.86 Hz，把重构SNR从17.07 dB提高到17.33 dB。绝对增益并不大，因此这里不能宣传为数量级提升。它的意义在于，这个方向在多类场景中可以重复出现，而且没有像激进门控那样明显放大身份风险。",
            "更重要的结果是Safety Selector。它在原网络、纯ACMD和门控ACMD候选之间进行选择，候选选择准确率达到87.9%。在normal、hard和stress三类独立分布上，受保护选择都优于固定使用门控ACMD。特别是困难近频场景，不能沿用普通场景阈值，而需要更保守的准入。",
            "下方安全代价写成J_safe。E_IF表示IF位置误差；E_id表示身份异常代价；E_jump表示突跳带误差；R_gap表示小间隔或近频风险。身份和小间隔项权重较高，是因为这两类错误往往不会明显恶化逐点MAE，却会破坏物理解释。系数0.75、0.25和0.75是当前验证范围内冻结的工程权重，不是普适常数，后续必须用独立盲测检查。",
            "PPT中没有再使用P3.5这一内部版本号。P3.5只是研发过程中的一次平衡参数迭代，正式汇报统一称为平衡门控版本，避免听众不知道内部代号。",
        ],
        "pointing": "依次指三项KPI、三类独立分布表格和下方J_safe。讲到权重时强调“当前冻结工程权重”。",
        "transition": "合成场景证明了机制可行，下面转向更关键的真实信号结果，并严格区分ACMD贡献和整体系统贡献。",
        "qa": [
            ("提升这么小，ACMD还有必要吗？", "单看平均MAE和SNR，提升确实有限；但ACMD提供的是与网络不同的物理候选。只在少数确有收益的样本接管，可提高困难样本上限，而安全门又使普通样本基本不受损。价值来自选择性增益和风险可控，而不是全局平均大幅提升。"),
            ("候选选择准确率87.9%如何定义？", "在带有参考IF或可计算安全代价的验证样本上，判断选择器是否选中了风险更低、综合代价更优的候选。它衡量选择决策，不等同于IF逐点准确率。"),
            ("J_safe的系数为什么这样设？", "它们来自当前合成验证中的风险平衡：身份和近频错误优先级更高，突跳项相对较低。系数属于冻结版本的工程超参数，需要在第三组独立数据上验证稳定性，不能宣称为理论最优。"),
            ("normal、hard、stress分别是什么？", "它们代表不同难度或扰动分布：normal为常规组合，hard强化近频、交叉等结构困难，stress进一步增加噪声或偏移。汇报时把它们解释为三类独立测试分布即可，不必使用内部生成器细节。"),
        ],
    },
    {
        "number": 7,
        "title": "实测数据1：总体重构较好，ACMD仅在擦碰信号接管",
        "time": "约2分40秒",
        "purpose": "逐项报告六类真实信号，并严格划分ACMD直接贡献与其他模块贡献。",
        "redline": "重构SNR不是IF真值；蝙蝠部分IF越过奈奎斯特；“水下关机”口头应更正为水轮机停机。",
        "script": [
            "这一页汇总实测数据1中的六类信号。首先说明两个命名口径：PPT表格中的“水下关机”准确名称应为水轮机停机振动；表格中的齿轮点蚀对应项目目录gear_spall，更规范地可称为轮齿剥落或局部剥落。汇报时建议使用规范名称，避免概念歧义。",
            "转子擦碰信号最终输出6/6个分量，重构SNR为23.04 dB，并且是这一组中唯一通过ACMD全部安全门的样本。ACMD在多个重叠窗口上都带来稳定收益，最差窗口没有明显退化，因此最终IF被ACMD修改。它是ACMD受门控接管的正例。",
            "水轮机停机振动输出4/4，重构SNR为7.08 dB。它还有论文多项式IF可作弱真值校验，匹配误差约0.21 Hz。但ACMD窗口收益为负或不一致，所以保持回退。蝙蝠回声在三分量网络基础上通过残差脊线补全到4/4，重构SNR为17.21 dB，ACMD也没有通过全记录门。这里要补充后续物理复核：按60 kHz采样率，奈奎斯特频率为30 kHz，而部分输出IF超过这一上限。因此该样本只能说明计数和波形重构较好，不能说明每条IF都物理有效，下一版必须加入奈奎斯特硬约束并重新校准频率标度。",
            "齿轮健康仅输出1/5，SNR为1.51 dB，是最明显的弱高阶分量漏检案例。齿轮磨损由上一版约2个分量提高到5/6，SNR提升约1.03 dB；轮齿剥落输出5条，相对论文至少4条的下限已经覆盖，但也可能存在一条近频重复计数。这两项提升主要来自active-count扩展到1到6、六槽位齿轮专家、候选扩展和统一ICCD评价，而不是ACMD。",
            "因此数据1的结论应分成两层。第一，整体重构主干对多类真实非平稳信号已经比较有效；第二，ACMD的真实接管非常克制，目前只在转子擦碰上直接改变最终IF。最后必须强调，重构SNR证明波形拟合程度，不单独证明每条IF的物理身份。没有逐点真值时，还需要TFR脊线、阶次关系和人工标注共同验证。",
        ],
        "pointing": "按表格从上到下快速过六类数据；在转子擦碰行停顿并指“接管”；然后指下方“ACMD直接贡献/整体系统贡献”；最后读出红色SNR警告。",
        "transition": "第一组数据暴露的是弱高阶分量问题；第二组数据进一步暴露了输入时间尺度、跨窗过计数和雷达表示问题。",
        "qa": [
            ("为什么只有擦碰信号使用ACMD？", "因为只有它同时满足领域准入、局部平均收益、最差窗口保护、全记录收益和轨迹一致性。其他样本即使个别窗口有提升，也未形成稳定全记录证据，所以回退。"),
            ("齿轮磨损和剥落为什么不能算ACMD贡献？", "这两项的最终IF没有被ACMD修改。改进来自active-count 1到6、齿轮六槽位专家、残差候选和统一ICCD安全评价。汇报中必须区分模块直接贡献与系统整体贡献。"),
            ("重构SNR高为什么IF还可能错？", "多个不同IF组合可能重构出相似波形，尤其在近频、谐波和分量交换情况下。SNR只评价x与重构xhat的差异，不评价每条轨迹是否沿正确脊线、是否保持身份或是否满足奈奎斯特约束。"),
            ("蝙蝠4/4还能说效果好吗？", "只能说参考分量数量一致、时域重构较好；后续审计发现部分IF超过30 kHz奈奎斯特上限，因此轨迹物理有效性不完整。应明确标为部分有效，并在下一版加硬频率边界。"),
            ("齿轮剥落5/4一定是过计数吗？", "论文给出的更接近“至少4条可诊断分量”的下限。第5条可能是真实弱分量，也可能是近频重复轨迹。没有转速阶次或逐点脊线标注时不能下定论，所以当前报告为满足下限但计数解释待核。"),
        ],
        "extras": [
            ("六类信号答辩速记", [
                "擦碰：6/6，23.04 dB，唯一ACMD接管。",
                "水轮机停机：4/4，7.08 dB，多项式参考MAE约0.21 Hz，ACMD回退。",
                "蝙蝠：4/4，17.21 dB，但存在超奈奎斯特IF，物理有效性需修正。",
                "齿轮健康：1/5，当前最明显漏计数。",
                "齿轮磨损：5/6，提升主要来自1到6专家，不是ACMD。",
                "轮齿剥落：5条覆盖至少4条下限，但可能轻微过计数。",
            ])
        ],
    },
    {
        "number": 8,
        "title": "实测数据2推动五项优化，并实现已知样本5/5正确",
        "time": "约2分40秒",
        "purpose": "用“问题—优化—结果”闭环解释五项系统升级和雷达结果。",
        "redline": "5/5只针对五个有明确参考K的非复数样本；不能外推为未知分布100%准确率。",
        "script": [
            "数据2的价值不只是最终数字，而是形成了从真实失败、原因定位到模块化修正的闭环。初始流程在七个有参考分量数的代理任务上精确率只有42.9%。主要问题有三个。第一，不同长度、不同中心频率的信号都被直接压缩到1024点，导致网络看到的有效频率循环数完全不同。第二，短窗局部重构虽然容易获得较高SNR，但active-count容易饱和到K等于6，形成局部拟合好、全记录过计数。第三，复数雷达被拆成实部和虚部两个实值代理任务，无法恢复有符号多普勒，也难以保持交叉后的身份。",
            "针对这些问题，我们实施了五项优化。第一，建立频率循环数自适应入口，根据整段TFR中的主频和频带，为每个频带选择能够包含合适循环数的窗口，宽频信号则进入滤波器组。这样仍保持网络1024点接口，但1024点对应的物理时间尺度变成自适应。第二，加入跨窗轨迹匹配、持续性、谱能量、分量能量和残差收益联合裁剪，短窗候选不再直接决定整段K。第三，重训active-count 1到6，强化五阶谐波、弱分量、近频、交叉、高频声学和域外拒识。第四，为雷达建立I/Q双通道有符号IF网络。第五，ACMD增加领域准入、全记录收益、脊线一致性和粗糙度门。",
            "优化以后，五个有明确参考K的非复数样本全部计数正确：虎鲸S2为5/5，虎鲸S1为3/3，原始单转子为1/1，5 dB加噪单转子为1/1，五阶转子为5/5。其中原始单转子使用全记录安全回退，说明最终正确结果不一定来自更复杂路径，而可能来自正确拒绝局部过计数。",
            "雷达则不再拆分实部和虚部，而是一次输出3条有符号IF。相对v1，稳定段MAE下降31.0%，交叉段MAE下降36.1%，身份抖动RMS下降55.3%；实测范围约负24.8到正26.7 Hz，三条轨迹能够穿越正负频率。ACMD在这一组没有最终接管。雷达实部代理曾有约1.11 dB收益，但因领域不匹配被拒绝，这说明领域安全门按设计工作。",
            "最后说明两个统计口径。第一，5/5只代表当前五个明确参考K的非复数记录，不代表未知分布上准确率为100%；复数雷达是单独的一项K等于3任务。第二，优化前平均SNR 3.00 dB与优化后1.73 dB来自不同源空间和评估器，不能直接比较升降。本页可比的指标是计数结果、雷达MAE和身份稳定性。",
        ],
        "pointing": "按三栏顺序讲：左侧只说三个核心问题，中部按1到5数优化，右侧强调5/5和雷达三项下降；最后读底部红色评估口径。",
        "transition": "把这些模块合并后，当前系统已经形成双入口、多候选、跨窗融合和安全回退的完整闭环。",
        "qa": [
            ("为什么优化前是7个样本，优化后只说5/5？", "旧流程把雷达实部、虚部等代理任务也纳入已知计数统计。重构后，五个非复数且有明确参考K的样本作为统一计数回归，复数雷达改为一个专用I/Q任务单独报告。因此两个统计集合并不完全相同。"),
            ("5/5能证明模型泛化了吗？", "不能。样本量只有5，而且阈值曾根据第二组数据校准。它只能证明当前指定记录被修正，不能外推到未知分布。下一步必须冻结模型和阈值，用第三组独立数据盲测。"),
            ("为什么不比较优化前后平均SNR？", "两次SNR来自不同源空间、归一化和评估器。跨评估器直接比较会把口径变化误认为性能变化。正确做法是在同一记录、同一评估器内比较候选，跨版本则使用计数、参考IF MAE和身份指标。"),
            ("频率循环数自适应入口与简单滑窗有什么区别？", "普通滑窗长度固定；自适应入口先估计主频和频带，再选择让网络看到相近物理循环数的窗口，必要时先分带。它保持样本点接口固定，但统一的是物理信息量而不是绝对时间长度。"),
            ("为什么雷达必须用I/Q双通道？", "I/Q共同编码复数幅值和相位。只用实部或虚部会丢失旋转方向，正负多普勒不可区分。I/Q联合特征包含单位复谱和相位增量，才能输出有符号IF并保持穿越身份。"),
        ],
    },
    {
        "number": 9,
        "title": "当前系统以自适应入口、物理候选和安全回退形成闭环",
        "time": "约1分40秒",
        "purpose": "按数据流解释完整架构，并总结优势与当前边界。",
        "redline": "不要把系统描述成单个端到端黑盒；它是可分解、可拒识、可回退的组合链路。",
        "script": [
            "这张图是当前完整系统。入口分成两类。机械振动、水声和其他单通道实值信号先计算TFR，由频率循环数自适应入口决定窗口长度或滤波器组；复数雷达I/Q则进入专用有符号IF分支，保留正负频率和相位信息。",
            "进入主干以后，v3通用active-count模型负责K等于1、K等于6和域外拒识，同时在中间分量场景下允许v4专家受控接管。部署条件是：只有v3已经判断为K等于2到5，且置信度不低于0.25，v4才有资格替换；否则保持v3结果。这样避免中间专家改善K等于2到5的同时遗忘端点类别。",
            "随后，各类IF专家生成候选，统一经过可微ICCD完成重构和残差评价。ACMD在旁路中生成精修候选，但不覆盖主路径。长记录或多频带记录再通过跨窗匹配、持续性、谱能量和残差收益联合裁剪。最后，系统检查全记录收益、脊线一致性、IF粗糙度、身份连续性和领域准入，决定输出候选还是回退。",
            "当前优势是覆盖多领域输入、支持K等于1到6、能显式拒识域外样本，并把网络预测转换成可解释重构证据。当前边界也很明确：在困难独立合成盲测上，v3加v4门控方案总体精确率约49.06%，正负1准确率79.44%，域外拒识100%；K等于2到5仍有明显混淆。齿轮弱高阶分量和雷达交叉身份也是主要短板。因此现阶段已经从“能不能重构”推进到“分量是否真实存在、身份是否连续、跨域置信度是否可靠”。",
        ],
        "pointing": "沿图从左到右讲数据流；遇到雷达分支时指出单独入口；最后指图下方“优势/边界”总结。",
        "transition": "基于这套完整链路，最后一页给出阶段结论和下一阶段的冻结盲测计划。",
        "qa": [
            ("为什么v4中间专家不直接替换v3？", "v4在K=2到5上的精确率由35.99%提高到50.89%，但明显遗忘K=1和K=6，单独使用总体精确率只有36.01%。因此只有v3已进入中间K且置信度达到0.25时才让v4接管。"),
            ("49.06%看起来不高，为什么还说系统有进展？", "这是包含K=2到5强混淆和域外样本的困难独立盲测，评价目标比第二组实测回归更严格。总体精确率仍有限，但正负1准确率接近80%、OOD拒识保持100%，而真实指定样本5/5计数正确。进展在于失败边界可测、可拒识和可回退，不是声称问题已解决。"),
            ("规则这么多会不会影响实时性？", "当前阶段重点是离线科研验证，尚未给出实时部署承诺。工程上可让ACMD和多窗口精修只在低置信或困难样本触发，常规样本走网络主干，从而控制额外计算量。下一阶段需要补充端到端时延和资源评估。"),
            ("跨窗匹配为什么用匈牙利算法？", "它把上一窗口轨迹与当前窗口候选之间的位置、趋势和重叠区一致性转成代价矩阵，求一对一全局最小匹配，避免贪心匹配在近频场景中重复占用同一轨迹。未来可学习化，但规则仍保留为安全回退。"),
        ],
    },
    {
        "number": 10,
        "title": "下一阶段应以冻结方案开展第三组独立盲测",
        "time": "约1分30秒",
        "purpose": "用四点结论收束，并明确第三组盲测和两项最高优先级。",
        "redline": "当前尚无实测数据3，不能声称第三组真实盲测已经完成。",
        "script": [
            "最后总结四点。第一，ACMD已经从无条件物理后处理，经过门控残差、场景保护和多候选选择，演化为真实信号上的受门控精修候选。第二，实测数据1说明当前重构主干总体有效，但ACMD真实接管非常克制，目前只有转子擦碰通过全部安全门。第三，实测数据2推动了频率循环数自适应、跨窗联合裁剪、active-count 1到6重训和雷达I/Q有符号IF分支，五个明确参考K的非复数样本达到5/5计数一致。第四，ACMD最合适的结合方式是并联候选、安全选择和原结果回退，不建议无条件串联。",
            "下一阶段的第一优先级不是继续针对第二组调参，而是冻结当前模型、阈值和评估脚本，等待独立第三组真实数据进行盲测。盲测前只登记文件哈希、采样率、通道定义和允许的预处理；首次推理结果写入只读目录；推理完成以后再解封参考标签；所有失败样本必须报告；如果修改模型、门限或预处理，必须另建版本，不能覆盖第一次盲测。",
            "算法优化上，最高优先级有两项。第一，继续解决active-count的K等于2到5混淆，通用模型守住K等于1、K等于6和拒识，中间专家只在满足准入条件时接管。第二，继续降低雷达交叉邻域的身份抖动，增加跨交叉身份损失、速度和加速度连续性以及复数域重构约束。与此同时，还要用真实转速阶次或人工脊线补强齿轮弱高阶分量，并为蝙蝠等高频声学输出增加奈奎斯特硬约束。",
            "因此本阶段可以把成果概括为：已经建立了重构效果较好、困难场景可诊断、物理精修可控接入的系统基础；下一阶段的核心是用真正独立的数据检验分量存在性、身份连续性和跨域置信度是否可靠。我的汇报结束，请各位老师批评指正。",
        ],
        "pointing": "结论讲完后停顿一秒，再讲盲测纪律。结束语不要再新增指标，保持收束。",
        "transition": "汇报结束。若老师提问，优先回答口径、贡献归属、泛化和失败样本。",
        "qa": [
            ("第三组盲测的最低验收标准是什么？", "当前计划包括：已知K精确率不低于旧流程42.9%，正负1准确率不低于80%，单分量转子不得输出K大于等于3，雷达必须输出有符号IF，ACMD必须通过完整安全门才可接管。更重要的是第一次结果不得被后续调参覆盖。"),
            ("为什么不继续在第二组上调到更高准确率？", "继续针对同一组数据调参会把测试集变成开发集，造成信息泄漏。当前5/5只能证明修正了指定样本，无法证明泛化。冻结后盲测才能估计真实外推能力。"),
            ("下一步最值得采集什么标注？", "齿轮数据优先采集转速、阶次轨迹或少量人工脊线，用于弱高阶分量存在性；雷达优先采集交叉邻域有符号IF或可由几何参数生成的参考轨迹；ACMD准入则需要包含成功接管和应当拒绝的成对样本。"),
            ("如果第三组结果下降怎么办？", "保留冻结版本的原始盲测结果，按失败类型分解为计数、入口、轨迹关联、领域拒识或ACMD准入问题。任何修改另建版本，再使用新的独立数据验证，不能回写第一次结果。"),
        ],
    },
]


GLOSSARY = [
    ("IF", "Instantaneous Frequency，瞬时频率；描述非平稳分量随时间变化的频率轨迹。"),
    ("ICCD", "本项目中的可微分量解调、重构和残差评价模块；所有候选的公共物理评价底座。"),
    ("ACMD", "基于解调包络相位变化估计局部频率修正的方法；在本项目中只作为精修候选。"),
    ("active-count", "有效分量数量K的预测模块；当前支持K=1到6并具有域外拒识。"),
    ("TFR", "Time-Frequency Representation，时频表示；用于观察能量脊线、估计频带和选择物理窗口。"),
    ("门控g(t)", "0到1的局部控制量；决定ACMD在某一时刻可以施加多强的更新。"),
    ("残差", "原信号减去当前重构后的剩余；用于发现漏检分量并判断新增候选是否有真实收益。"),
    ("身份连续性", "同一物理分量跨时间、跨窗口保持一致编号，不在交叉处任意交换。"),
    ("脊线一致性", "预测IF是否沿TFR中的高能量轨迹分布，是SNR之外的物理合理性证据。"),
    ("OOD拒识", "Out-of-Distribution rejection；对训练分布外样本拒绝高置信解释。"),
    ("Safety Selector", "在原网络、纯ACMD和门控ACMD候选之间按综合风险选择，并允许回退。"),
    ("频率循环数自适应入口", "根据主频和频带选择窗口或滤波器组，使不同记录进入网络时包含相近的物理循环数。"),
    ("重构SNR", "10log10(||x||²/||x-xhat||²)，衡量波形拟合；不能单独证明每条IF身份正确。"),
    ("奈奎斯特上限", "采样率的一半；实值离散信号中高于该频率的IF不具有直接物理可解释性。"),
]


GLOBAL_QA = [
    ("现阶段能否说“重构效果还是不错的”？", "可以，但要限定口径：数据1多数记录的时域重构SNR较高，数据2指定已知K样本计数已修正；同时必须承认健康齿轮漏计、蝙蝠物理越界、声学轨迹碎片化和雷达交叉身份等问题。更准确的表述是“重构主干总体有效，但IF物理可信度仍需独立验证”。"),
    ("ACMD在真实数据上只接管一次，是否说明它没有用？", "不是。受门控候选的目标本来就不是高接管率，而是在确有收益时提高上限、无收益时不伤害主流程。低接管率可能说明真实分布与精修器训练域不匹配，也说明安全门没有为了展示ACMD而强行接管。下一步要扩充成功与拒绝两类真实准入样本。"),
    ("系统是不是过度依赖规则？", "当前规则提供可解释安全边界，适合科研验证阶段。可以逐步把跨窗关联和准入评分学习化，但领域硬门、全记录收益和回退仍应保留。规则并不是最终性能上限，而是避免学习模块在域外数据上失控的护栏。"),
    ("如何证明网络到ICCD的转换有效？", "网络输出IF后，ICCD把抽象轨迹转成可重构分量，并在同一信号空间计算残差收益。有效性证据包括：IF沿TFR脊线、分量叠加能重构输入、移除某分量后残差变差、跨窗轨迹持续，以及有参考时IF误差下降。"),
    ("为什么既要MAE又要SNR？", "MAE评价轨迹位置，SNR评价波形重构；两者关注对象不同。MAE低但身份交换仍可能严重，SNR高也可能由错误轨迹组合实现。因此还必须加入身份、脊线、粗糙度和物理边界。"),
    ("当前最大的科学问题是什么？", "已经不是单纯拟合能力，而是分量存在性与身份可靠性：弱分量是否真实存在、近频和交叉后是否仍对应同一物理对象、模型在未知领域何时应拒识。"),
    ("如何避免第三组盲测信息泄漏？", "冻结模型、阈值、预处理和脚本；先登记哈希和数据定义；首次输出只读保存；全部推理完成后再解封标签；任何修改另建版本；报告全部失败样本。"),
    ("是否具备实时性？", "目前没有完成系统级实时性验收，不能直接宣称实时。可行的优化方向是让常规样本只走网络主干，ACMD和多窗口精修仅在低置信样本触发，并对模型蒸馏、窗口并行和滤波器组做加速。"),
    ("为什么开发型active-count 60.5%，独立盲测只有49.06%？", "两者分布不同。60.5%来自定向开发测试，49.06%来自强化K=2到5混淆和OOD样本的独立困难分布，不能视为同一测试集上的简单退化。独立盲测更接近下一阶段风险基线。"),
    ("最终推荐的结合方式是什么？", "自适应入口后由网络主干和场景专家生成全局IF，统一ICCD完成重构评价；ACMD并联生成局部精修候选；跨窗融合与Safety Selector检查领域、收益、脊线、粗糙度和身份；不通过则回退。即“并联候选+安全选择+原结果回退”。"),
]


def set_run_font(run, name: str = FONT, size: float | None = None, bold: bool | None = None, color: str | None = None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths_twips: list[int], indent_twips: int = 120):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_twips)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_twips))
    tbl_ind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_twips:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.first_child_found_in("w:tcW")
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths_twips[idx]))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("第 ")
    set_run_font(run, size=9, color=GRAY)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    r_fonts.set(qn("w:eastAsia"), FONT)
    r_fonts.set(qn("w:ascii"), FONT)
    r_fonts.set(qn("w:hAnsi"), FONT)
    r_pr.append(r_fonts)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "18")
    r_pr.append(sz)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), GRAY)
    r_pr.append(color)
    r.append(r_pr)
    t = OxmlElement("w:t")
    t.text = "1"
    r.append(t)
    fld.append(r)
    paragraph._p.append(fld)
    run2 = paragraph.add_run(" 页")
    set_run_font(run2, size=9, color=GRAY)


def set_paragraph_border(paragraph, color=NAVY, size=12, space=4, position="bottom"):
    p = paragraph._p
    p_pr = p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    edge = OxmlElement(f"w:{position}")
    edge.set(qn("w:val"), "single")
    edge.set(qn("w:sz"), str(size))
    edge.set(qn("w:space"), str(space))
    edge.set(qn("w:color"), color)
    p_bdr.append(edge)


def configure_styles(doc: Document):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.widow_control = True

    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 14, 7),
        ("Heading 3", 12, DARK_BLUE, 10, 5),
    ):
        style = styles[name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for list_name in ("List Bullet", "List Number"):
        style = styles[list_name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        style.font.size = Pt(10.5)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25

    caption = styles["Caption"]
    caption.font.name = FONT
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    caption.font.size = Pt(9)
    caption.font.color.rgb = RGBColor.from_string(GRAY)
    caption.font.italic = False
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(8)


def configure_page(doc: Document):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.8)
    section.bottom_margin = Cm(1.8)
    section.left_margin = Cm(1.8)
    section.right_margin = Cm(1.8)
    section.header_distance = Cm(0.9)
    section.footer_distance = Cm(0.9)

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = hp.add_run("ACMD加入至当前阶段成果汇报｜配套讲解文稿")
    set_run_font(run, size=9, color=GRAY)
    set_paragraph_border(hp, color="C9D5DF", size=4, space=3, position="bottom")

    footer = section.footer
    fp = footer.paragraphs[0]
    add_page_number(fp)


def add_title(doc: Document):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(28)
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("ACMD加入至当前阶段成果汇报")
    set_run_font(run, size=26, bold=True, color=NAVY)
    set_paragraph_border(p, color=ORANGE, size=18, space=8, position="bottom")

    p2 = doc.add_paragraph()
    p2.paragraph_format.space_after = Pt(20)
    run = p2.add_run("配套讲解文稿与答辩问答")
    set_run_font(run, size=18, bold=True, color=BLUE)

    meta = doc.add_table(rows=4, cols=2)
    meta.style = "Table Grid"
    set_table_geometry(meta, [1900, 7840])
    entries = [
        ("对应PPT", "ACMD加入至当前阶段成果汇报_20260731.pptx（10页）"),
        ("建议时长", "约16-18分钟；压缩版可控制在12分钟"),
        ("文稿结构", "逐页正式讲稿、指图提示、过渡句、老师可能追问及回答"),
        ("版本日期", "2026-08-01；已纳入实测逐项复核后的口径修正"),
    ]
    for row, (label, value) in zip(meta.rows, entries):
        set_cell_shading(row.cells[0], LIGHT_BLUE)
        row.cells[0].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        row.cells[1].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p0 = row.cells[0].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p0.add_run(label), size=10, bold=True, color=NAVY)
        p1 = row.cells[1].paragraphs[0]
        set_run_font(p1.add_run(value), size=10.5, color=INK)

    doc.add_paragraph()
    add_callout(doc, "使用原则", [
        "正文可以直接照读，但建议按自己的语速做少量口语化调整。",
        "带“口径提醒”的内容必须保留，它们用于避免把局部结果夸大为泛化结论。",
        "老师追问时先回答结论，再补指标和限制；不要先堆内部版本号。",
    ], LIGHT_ORANGE, ORANGE)
    doc.add_page_break()


def add_callout(doc: Document, title: str, bullets: Iterable[str], fill: str, accent: str):
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [CONTENT_TWIPS])
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(5)
    set_run_font(p.add_run(title), size=11, bold=True, color=accent)
    for item in bullets:
        bp = cell.add_paragraph(style="List Bullet")
        set_run_font(bp.add_run(item), size=10.2, color=INK)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_timing_overview(doc: Document):
    doc.add_heading("使用说明与时间安排", level=1)
    p = doc.add_paragraph()
    p.add_run("建议汇报时长：").bold = True
    p.add_run("16-18分钟。若需要压缩至12分钟，可减少每页追问解释，只保留各页第一、第二段以及过渡句。")
    p = doc.add_paragraph()
    p.add_run("核心叙事：").bold = True
    p.add_run("接入动机 → 公式机制 → 身份矛盾 → 安全化 → 合成验证 → 两组实测 → 完整系统 → 冻结盲测。")

    doc.add_heading("逐页时间建议", level=2)
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    set_table_geometry(table, [800, 1450, 4300, 3190])
    headers = ["页码", "时间", "页面主题", "一句话任务"]
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell_shading(cell, NAVY)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(header), size=9.5, bold=True, color=WHITE)
    for slide in SLIDES:
        cells = table.add_row().cells
        vals = [str(slide["number"]), slide["time"], slide["title"], slide["purpose"]]
        for idx, (cell, value) in enumerate(zip(cells, vals)):
            if slide["number"] % 2 == 0:
                set_cell_shading(cell, LIGHT_GRAY)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx < 2 else WD_ALIGN_PARAGRAPH.LEFT
            set_run_font(p.add_run(value), size=9, color=INK)
    doc.add_paragraph()
    add_callout(doc, "全场必须守住的四个口径", [
        "ACMD直接贡献只有转子擦碰；齿轮提升来自active-count、专家、候选扩展与统一ICCD评价。",
        "5/5只适用于第二组五个明确参考K的非复数记录，不代表未知分布100%准确。",
        "重构SNR只能证明波形拟合，不能独立证明每条IF物理正确。",
        "第三组真实数据尚未到位，当前只能提出冻结盲测方案，不能声称已经完成盲测。",
    ], LIGHT_RED, RED)


def add_slide_image(doc: Document, slide_number: int):
    image_path = SLIDE_DIR / f"slide-{slide_number}.png"
    if not image_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(str(image_path), width=Cm(16.2))
    cap = doc.add_paragraph(style="Caption")
    cap.add_run(f"对应PPT第{slide_number}页")


def add_slide_metadata(doc: Document, slide: dict):
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    set_table_geometry(table, [1500, 4240, 4000])
    blocks = [
        ("建议时间", slide["time"], LIGHT_BLUE, BLUE),
        ("本页任务", slide["purpose"], LIGHT_GREEN, GREEN),
        ("口径红线", slide["redline"], LIGHT_RED, RED),
    ]
    for cell, (title, body, fill, accent) in zip(table.rows[0].cells, blocks):
        set_cell_shading(cell, fill)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(3)
        set_run_font(p.add_run(title + "\n"), size=9.5, bold=True, color=accent)
        set_run_font(p.add_run(body), size=9.2, color=INK)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_qa_table(doc: Document, qa: list[tuple[str, str]]):
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    set_table_geometry(table, [3100, 6640])
    for cell, header in zip(table.rows[0].cells, ["老师可能追问", "建议回答"]):
        set_cell_shading(cell, NAVY)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(header), size=10, bold=True, color=WHITE)
    for idx, (question, answer) in enumerate(qa):
        cells = table.add_row().cells
        if idx % 2 == 1:
            set_cell_shading(cells[0], LIGHT_GRAY)
            set_cell_shading(cells[1], LIGHT_GRAY)
        cells[0].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        cells[1].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        p0 = cells[0].paragraphs[0]
        set_run_font(p0.add_run(question), size=9.5, bold=True, color=DARK_BLUE)
        p1 = cells[1].paragraphs[0]
        set_run_font(p1.add_run(answer), size=9.5, color=INK)


def add_slide_section(doc: Document, slide: dict):
    doc.add_page_break()
    doc.add_heading(f"第{slide['number']}页｜{slide['title']}", level=1)
    add_slide_image(doc, slide["number"])
    add_slide_metadata(doc, slide)
    doc.add_heading("正式讲稿", level=2)
    for text in slide["script"]:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.74)
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        set_run_font(p.add_run(text), size=11, color=INK)

    add_callout(doc, "指图与停顿提示", [slide["pointing"]], LIGHT_BLUE, BLUE)
    add_callout(doc, "页间过渡", [slide["transition"]], LIGHT_ORANGE, ORANGE)

    for extra_title, items in slide.get("extras", []):
        doc.add_heading(extra_title, level=2)
        for item in items:
            p = doc.add_paragraph(style="List Bullet")
            set_run_font(p.add_run(item), size=10.5, color=INK)

    doc.add_heading("本页可能追问", level=2)
    add_qa_table(doc, slide["qa"])


def add_glossary(doc: Document):
    doc.add_page_break()
    doc.add_heading("附录A｜术语统一解释", level=1)
    p = doc.add_paragraph("以下术语建议按本项目中的实际作用解释，不只给英文全称。")
    p.paragraph_format.space_after = Pt(8)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    set_table_geometry(table, [2300, 7440])
    for cell, header in zip(table.rows[0].cells, ["术语", "本项目中的含义与作用"]):
        set_cell_shading(cell, NAVY)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p.add_run(header), size=10, bold=True, color=WHITE)
    for idx, (term, definition) in enumerate(GLOSSARY):
        cells = table.add_row().cells
        if idx % 2 == 1:
            set_cell_shading(cells[0], LIGHT_GRAY)
            set_cell_shading(cells[1], LIGHT_GRAY)
        p0 = cells[0].paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_run_font(p0.add_run(term), size=9.5, bold=True, color=DARK_BLUE)
        p1 = cells[1].paragraphs[0]
        set_run_font(p1.add_run(definition), size=9.5, color=INK)


def add_global_qa(doc: Document):
    doc.add_page_break()
    doc.add_heading("附录B｜综合答辩问题库", level=1)
    p = doc.add_paragraph("回答顺序建议：先给结论，再给一到两个关键指标，最后主动说明适用边界。")
    p.paragraph_format.space_after = Pt(10)
    add_qa_table(doc, GLOBAL_QA)


def add_one_page_cheat_sheet(doc: Document):
    doc.add_page_break()
    doc.add_heading("附录C｜上台前一页速记", level=1)
    add_callout(doc, "四句主结论", [
        "ACMD不是替代网络主干，而是受门控的局部物理精修候选。",
        "真实数据1中只有转子擦碰被ACMD修改；其他提升不能归因于ACMD。",
        "真实数据2的五个明确K样本达到5/5，但这不是未知分布泛化率。",
        "下一步冻结当前阈值，用独立第三组数据盲测，重点解决K=2到5和雷达交叉身份。",
    ], LIGHT_GREEN, GREEN)
    add_callout(doc, "四个绝不能说错的点", [
        "不能说SNR高就等于IF完全正确。",
        "不能把内部版本号P3.5当成听众已知术语。",
        "不能直接比较优化前3.00 dB与优化后1.73 dB。",
        "不能声称第三组真实数据盲测已经完成。",
    ], LIGHT_RED, RED)
    add_callout(doc, "遇到不会回答的问题", [
        "先区分“当前已经验证”与“下一步需要验证”。",
        "说明现有证据来源：参考K、TFR脊线、重构残差、身份指标或物理边界。",
        "如果缺少逐点真值，明确说当前只能给出代理证据，不能下绝对结论。",
    ], LIGHT_ORANGE, ORANGE)

    doc.add_heading("参考来源", level=2)
    sources = [
        "stage2_iccd/reports/ACMD至当前成果汇报文本_20260731.md",
        "stage2_iccd/reports/acmd_gated_residual_summary.md",
        "stage2_iccd/reports/acmd_safety_selector_summary.md",
        "stage2_iccd/runs/real_signal_validation_v2_1to6/summary.json",
        "stage2_iccd/runs/adaptive_set2_v6_gated_known/summary.json",
        "stage2_iccd/reports/五项优化实施与实测验证_20260730.md",
        "stage2_iccd/reports/active与雷达身份优化_盲测总结_20260730.md",
        "output/pdf/实测数据逐项验证与优缺点报告_20260731.pdf",
    ]
    for source in sources:
        p = doc.add_paragraph(style="List Bullet")
        set_run_font(p.add_run(source), size=9.5, color=GRAY)


def build_document() -> Path:
    doc = Document()
    configure_styles(doc)
    configure_page(doc)
    doc.core_properties.title = "ACMD加入至当前阶段成果汇报配套讲解文稿"
    doc.core_properties.subject = "逐页讲稿、过渡句与答辩问答"
    doc.core_properties.author = "ICCD-神经网络-ACMD项目"
    doc.core_properties.keywords = "ACMD, ICCD, IF, active-count, 实测验证, 讲稿"

    add_title(doc)
    add_timing_overview(doc)
    for slide in SLIDES:
        add_slide_section(doc, slide)
    add_glossary(doc)
    add_global_qa(doc)
    add_one_page_cheat_sheet(doc)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build_document())
