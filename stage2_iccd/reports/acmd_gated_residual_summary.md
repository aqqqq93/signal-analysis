# ACMD 可微展开与门控残差头实验总结

生成时间：2026-07-18

## 1. 本次实验目的

本次尝试不是替换已有 Stage2 主线模型，而是在独立旁路中验证一个问题：

> 能否借鉴 ACMD 的 IF 更新思想，在可微 ICCD 重构之后增加一个物理可解释的 IF 精修步骤，并在 ACMD 更新量外面加一个小型门控/残差头，让模型学习“什么时候信 ACMD、信多少、哪些区域不该更新”。

重点关注两个风险场景：

- near_parallel：两条 IF 长时间接近，模型容易把两条分量相互拉偏。
- crossing：两条 IF 短时间交叉，模型容易发生身份交换。

因此本次实验不仅看 IF MAE 和重构 SNR，也额外看 identity consistency。这里的 identity consistency 用 IF 时间斜率变化衡量，数值越小，说明模型越少破坏原候选轨迹的局部身份连续性。

## 2. ACMD 方法如何接入当前项目

当前项目已有 Stage2 可微 ICCD 层。ICCD 的作用是：给定当前 IF 估计，构造调频字典，并求解每个分量的幅值包络/相位相关系数，从而完成信号重构。

ACMD 的核心思想是：如果当前 IF 不够准确，解出的正交包络会携带一个相位旋转误差。通过这个误差可以反推出 IF 应该往哪个方向修正。

本次实现路径如下：

1. 输入初始 IF。
2. 用当前 IF 进入可微 ICCD，求出每个分量的余弦包络 `a(t)` 和正弦包络 `b(t)`。
3. 用 ACMD 的 arctangent IF 更新公式估计频率误差：

   `delta_f = (a * b' - b * a') / (2 * pi * (a^2 + b^2))`

4. 对 `delta_f` 做二阶差分低通平滑，避免噪声导致更新量剧烈抖动。
5. 按照可学习步长更新 IF：

   `IF_new = IF_old - step * smooth_delta`

6. 将上述过程展开为若干层，使其像神经网络层一样可以反向传播。

这相当于把 ACMD 从传统迭代算法改写成了“可微算法展开层”：每一层仍保留 ACMD 的物理含义，但 `beta`、`step` 等参数可以通过训练自动调整。

## 3. 门控/残差头如何使用 ACMD

直接使用 ACMD 有一个问题：ACMD 会倾向于根据局部重构误差修正 IF，但在 crossing 和 near_parallel 区域，局部能量可能来自多个分量混合。此时 ACMD 的更新方向不一定代表“身份正确”的方向。

因此本次在 ACMD delta 外面增加了一个小型头：

`applied_delta = gate * step * smooth_delta + residual`

其中：

- `smooth_delta`：ACMD 物理公式给出的平滑更新量。
- `gate`：范围为 0 到 1，表示当前时刻、当前分量信不信 ACMD。
- `residual`：一个很小的额外修正量，用来补偿 ACMD 公式不能表达的局部误差。
- `applied_delta`：最终真正作用到 IF 上的更新量。

门控/残差头的输入特征包括：

- 当前 IF 的归一化位置。
- ACMD 平滑 delta。
- ACMD 原始 delta。
- 分量之间的最小频率间隔。
- IF 局部速度。
- ICCD 解出的包络幅值。
- ACMD delta 的绝对强度。

为了保护 near_parallel 和 crossing，本次还加入了 small-gap 保护项：当两条 IF 的频率间隔很小时，对 `applied_delta` 进行惩罚。直观上就是：两条轨迹贴得越近，模型越应该谨慎更新。

## 4. 有无使用 ACMD 的对比

对比口径如下：

- 无 ACMD：只使用初始 IF 进入 ICCD 重构，不进行 ACMD 更新。
- 纯 ACMD：使用 ACMD 物理更新，但不加可学习门控/残差头。
- ACMD + 激进门控残差：允许模型较大幅度使用门控和残差追求 IF MAE / SNR 改善。
- ACMD + 身份保护门控：强约束 near_parallel / crossing 的更新，优先保护身份一致性。

### 4.1 总体指标

| 方法 | Aggregate IF MAE (Hz) | Aggregate SNR (dB) | Identity consistency (Hz) | 结论 |
|---|---:|---:|---:|---|
| 无 ACMD | 4.67 | 16.43 | - | 初始 IF 可用，但仍有较大偏差 |
| 纯 ACMD | 4.04 | 16.96 | 0.085 | 稳定改善 IF 和重构，是可靠物理基线 |
| ACMD + 激进门控残差 | 2.62 | 20.10 | 0.751 | IF 和 SNR 提升最大，但身份一致性明显变差 |
| ACMD + balanced 门控残差 | 3.38 | 18.15 | 0.301 | 比纯 ACMD 更准，但身份风险仍偏高 |
| ACMD + small-gap 门控 | 3.57 | 17.82 | 0.308 | gate 会在近距离区域下降，但身份保护仍不足 |
| ACMD + 强保护门控 | 4.26 | 16.79 | 0.047 | 身份保护最好，但 IF 精修收益不足 |

### 4.2 near_parallel 场景

| 方法 | IF MAE (Hz) | Identity consistency (Hz) | Gate mean | 结论 |
|---|---:|---:|---:|---|
| 纯 ACMD | 4.54 | 0.100 | - | 稳定但修正有限 |
| 激进门控残差 | 3.01 | 0.750 左右 | 0.723 | IF 明显更贴近，但身份风险过高 |
| small-gap 门控 | 4.21 | 0.255 | 0.319 | 已学会降低 gate，但仍会扰动身份 |
| 强保护门控 | 4.83 | 0.0065 | 0.034 | 基本关闭危险区域更新，身份保护很好，但 IF MAE 退化 |

### 4.3 crossing 场景

| 方法 | IF MAE (Hz) | Identity consistency (Hz) | Gate mean | 结论 |
|---|---:|---:|---:|---|
| 纯 ACMD | 3.85 - 4.10 | 0.075 | - | 物理基线较稳 |
| 激进门控残差 | 2.46 | 0.26 - 0.75 | 0.859 | IF MAE 大幅下降，但存在身份交换风险 |
| small-gap 门控 | 3.46 | 0.271 | 0.811 | IF 有改善，但 gate 没有足够关闭交叉区 |
| 强保护门控 | 4.04 | 0.058 | 0.618 | 身份保护优于纯 ACMD，但 IF MAE 略差 |

### 4.4 local_jump 场景补充

local_jump 已经在本轮 ACMD 旁路评估中出现，但上一版总结没有单独列出，因此容易让人误以为漏测。需要强调的是：local_jump 不能只看全局 IF MAE，还要单独看 jump center error、跳变前后拖尾和局部过渡带形状。

| 方法 | IF MAE (Hz) | Identity / slope consistency (Hz) | Gate mean | 结论 |
|---|---:|---:|---:|---|
| 无 ACMD | 约 4.49 | - | - | 初始 IF 有明显扰动 |
| 纯 ACMD | 约 3.86 | 0.079 | - | 在当前仿真设置下能改善平均 MAE |
| 激进门控残差 | 约 2.63 | 未作为 jump 专项指标独立汇总 | 约 0.91 | 平均 MAE 改善明显，但可能存在跳变边界被平滑拖尾的风险 |
| small-gap 门控 | 约 3.28 | 0.340 | 0.798 | 平均 MAE 优于纯 ACMD，但局部身份/斜率扰动偏大 |
| 强保护门控 | 约 4.01 | 0.058 | 0.646 | 身份扰动较小，但平均 MAE 略弱于纯 ACMD |

因此，当前结论不是“ACMD 已经不适合 local_jump”，也不是“ACMD 可直接用于 local_jump”，而是：

- 从全局 IF MAE 看，激进 ACMD 在当前仿真 local_jump 上有收益。
- 从物理形状看，ACMD 的低通更新天然可能把突变点拉成斜坡。
- 下一步必须增加 jump center error、jump band MAE、非跳变段 MAE 三个拆分指标。
- 在这些专项指标稳定前，默认 Pipeline 中不应让 ACMD 自动接管 local_jump。

## 5. 主要发现

第一，纯 ACMD 是有帮助的。它不依赖额外黑盒网络，只通过 ICCD 解出的包络反推 IF 修正方向，整体 IF MAE 从约 4.67 Hz 降到约 4.04 Hz，说明 ACMD 的物理更新和当前 ICCD 展开层是能打通的。

第二，ACMD + 门控残差头可以显著提升 IF 精度。在激进配置下，aggregate IF MAE 降到 2.62 Hz，crossing 降到 2.46 Hz，near_parallel 降到 3.01 Hz，说明模型确实学到了如何在 ACMD 之外做有效补偿。

第三，单纯追求 IF MAE 会破坏身份一致性。激进版本虽然误差小，但 identity consistency 从纯 ACMD 的 0.085 Hz 上升到 0.751 Hz。这说明模型可能通过局部大幅修正获得更低平均误差，却让轨迹身份在 crossing / near_parallel 附近变得不稳定。

第四，强保护配置证明 gate 是可控的。near_parallel 的 gate mean 被压到 0.034，identity consistency 降到 0.0065，说明门控头确实能学会“哪些地方不该更新”。但过强保护会让 IF MAE 退化，说明不能用一个固定权重同时覆盖所有场景。

第五，local_jump 需要单独拆解。当前全局 MAE 没有显示 ACMD 灾难性退化，但这不能说明跳变位置已经安全。原因是全局 MAE 可能被长时间平稳段稀释，而真正危险的是跳变中心附近的拖尾和过冲。

第六，当前最合理的结论不是“门控残差无效”，而是“需要场景化选择”。简单场景应使用激进更新追求精度，near_parallel / crossing 应使用保护更新避免身份交换；local_jump 应在 jump_mask 外允许 ACMD，在 jump_mask 内默认关闭或强保护。

## 6. 当前代码状态

新增内容是独立实验分支，没有替换旧 Stage2 主线：

- `stage2_iccd/src/stage2_iccd/acmd_unrolled.py`
  - ACMD 可微展开层。
  - ACMD 物理 delta。
  - 可学习 `beta` 和 `step`。
  - `gated_residual` 模式。

- `stage2_iccd/src/stage2_iccd/train_acmd_unrolled.py`
  - ACMD 旁路训练脚本。
  - 支持 `physics` 和 `gated_residual` 两种模式。
  - 输出无 ACMD、纯 ACMD、未训练门控、训练后门控的对比。
  - 增加 identity loss、residual loss、small-gap protection loss。

- `stage2_iccd/src/stage2_iccd/smoke_acmd_unrolled.py`
  - 快速验证 ACMD 分支能否前向、反向传播。

已完成验证：

- `compileall stage2_iccd/src`
- `stage2_iccd.smoke_acmd_unrolled`
- `stage2_iccd.smoke_test`
- `git diff --check`

## 7. 下一步优化方向

### 7.1 先做场景化 selector，而不是继续硬调统一权重

当前结果已经说明：激进版本负责降 IF MAE，保护版本负责守身份。下一步应训练一个轻量 selector，在推理时根据样本特征选择：

- 简单/远距离多分量：使用激进门控残差。
- near_parallel / crossing：使用保护门控残差。
- 不确定区域：保留 top-2 候选，让后续 ICCD 或质量头再判断。

selector 输入建议包括：

- component gap 的均值、最小值、低分位数。
- Stage1 top-2 置信度差。
- active-count 置信度。
- IF 局部斜率差和曲率突变。
- ACMD delta 的幅值、方差和方向一致性。

### 7.2 把身份一致性从“斜率约束”升级为“轨迹身份约束”

当前 identity consistency 只看斜率变化，不直接监督“第 1 条轨迹仍然是第 1 条轨迹”。后续应加入：

- crossing 前后速度方向一致性损失。
- Viterbi / Hungarian 的时序身份匹配。
- crossing 区域的局部身份交换惩罚。
- top-2 候选覆盖下的多假设身份保留。

这样可以避免模型通过交换轨迹来降低平均 MAE。

### 7.3 增加 ACMD 更新方向一致性约束

当前 ACMD 每一层都会重新根据 ICCD 包络估计 `delta_f`，如果相邻展开层的更新方向频繁反转，说明 ACMD 和 ICCD 重构可能在两个局部最优之间来回摆动。下一步应加入 delta direction consistency：

- 计算相邻展开层 `delta_applied[k]` 和 `delta_applied[k-1]` 的点积。
- 若点积为负，说明更新方向反转，应惩罚或压低 gate。
- crossing / near_parallel 的 small-gap 区域中，该惩罚权重应更高。
- 训练时记录 direction flip rate，作为 ACMD 是否稳定的准入指标。

### 7.4 对 gate 加物理约束，而不是只惩罚更新量

small-gap protection 目前惩罚的是最终更新量 `applied_delta`，但 gate 本身还没有被直接监督。后续可以增加：

- small-gap 区域 gate target：贴近/交叉时 gate 应低。
- high-confidence 区域 gate target：远离交叉且 ACMD delta 方向稳定时 gate 可以高。
- gate temporal smoothness：避免 gate 在时间上剧烈抖动。
- residual sparsity：只允许 residual 在少量必要位置工作。

### 7.5 将 ACMD 分支纳入 Stage2 质量选择头

当前 Stage2 质量头主要在已有候选之间选择。下一步应把 ACMD 结果作为新的候选：

- Stage1 初始 IF。
- 纯 ACMD refined IF。
- 激进 gated ACMD refined IF。
- 保护 gated ACMD refined IF。

然后用 oracle IF MAE 标签训练 error predictor，而不是只看重构残差。这样可以避免“重构残差小但身份错误”的问题。

### 7.6 给 local_jump 加专项准入规则

local_jump 应单独进入 ACMD 保护逻辑：

- 若 Stage1 jump head 判定为 local_jump，则 jump_mask 内默认 `gate=0` 或使用强保护 gate。
- jump_mask 外的平稳段可以继续使用纯 ACMD 或弱门控 ACMD。
- 评估时同时报告 global MAE、jump-band MAE、non-jump MAE、jump center error。
- 只有当 jump-band MAE 和 jump center error 均不退化时，ACMD 才能进入 local_jump 默认路径。

### 7.7 真实信号阶段先只微调 ACMD/Stage2，不解冻 Stage1

ACMD 的优势是物理可解释，适合先做真实信号域适应。真实信号进入时建议：

1. 固定 Stage1 IF-Net。
2. 用 Stage1 输出作为初始 IF。
3. 用纯 ACMD 和 gated ACMD 做 Stage2-only 微调。
4. 只优化重构、相位一致性、gate 稳定性和 residual 稀疏性。
5. 不要一开始解冻 Stage1，避免破坏已经稳定的脊线估计。

## 8. P3.5 最新推进结果

按照上述方向，已继续完成一轮 P3.5 优化，新增内容包括：

- ACMD 相邻展开层 `delta_applied` 方向一致性损失，用于监控和抑制更新方向反复横跳。
- small-gap gate 直接监督，不只惩罚最终更新量，也让 gate 本身在近并行/交叉区域降低。
- jump-aware update mask，利用仿真器已有的 `jump_center` 和 `jump_valid`，在跳变中心附近关闭 ACMD 更新。
- local_jump 专项指标：输出 jump-band MAE 和 non-jump MAE。
- ACMD 候选导出工具：生成 initial / pure ACMD / gated ACMD 三路候选的 oracle 标签。
- ACMD selector 训练工具：用 oracle IF MAE 标签训练轻量选择器，而不是使用重构残差。

### 8.1 P3.5 balanced ACMD 候选结果

最新较稳配置为 `acmd_unrolled_p35_balanced_v1`。它不是激进精修版本，而是带 direction consistency 与 jump-aware mask 的受控候选。

| 场景 | 纯 ACMD IF MAE (Hz) | P3.5 gated ACMD IF MAE (Hz) | 变化 | 备注 |
|---|---:|---:|---:|---|
| aggregate | 4.02 | 3.86 | -0.16 | 稳定小幅提升 |
| linear | 4.02 | 3.83 | -0.19 | 有收益 |
| quadratic | 4.00 | 3.83 | -0.18 | 有收益 |
| cubic | 4.05 | 3.87 | -0.18 | 有收益 |
| sinusoidal_fm | 4.00 | 3.83 | -0.17 | 有收益 |
| near_parallel | 4.00 | 3.88 | -0.12 | 有收益但身份仍需监控 |
| local_jump | 3.78 | 3.66 | -0.12 | jump-band 不被更新，non-jump 段改善 |
| crossing | 4.09 | 3.94 | -0.15 | 有收益但 direction flip 偏高 |
| tangent_or_overlap | 4.19 | 4.05 | -0.14 | 有收益 |

该版本的 aggregate SNR 从约 17.07 dB 提升到约 17.33 dB；direction flip rate 约 0.05。local_jump 中 jump-band MAE 与纯 ACMD 相同，说明 jump-mask 已经阻止 ACMD 在跳变中心附近改动；non-jump MAE 从约 3.75 Hz 降到约 3.62 Hz，说明 ACMD 仍可在跳变外平稳段发挥作用。

### 8.2 ACMD 候选导出与 selector 结果

已导出 `acmd_candidate_oracle_p35_v1`，每类 64 个样本，共 512 条候选样本。候选包括：

- `initial`：不使用 ACMD。
- `physics_acmd`：纯 ACMD。
- `gated_acmd`：P3.5 gated ACMD。

oracle 分布显示 gated ACMD 在多数样本上最好，但 near_parallel 仍有明显例外：

| 场景 | initial 最优 | pure ACMD 最优 | gated ACMD 最优 | 结论 |
|---|---:|---:|---:|---|
| linear | 0 | 1 | 63 | gated ACMD 几乎可直接用 |
| quadratic | 0 | 3 | 61 | gated ACMD 主导 |
| cubic | 4 | 4 | 56 | 少量样本应回退 |
| sinusoidal_fm | 1 | 2 | 61 | gated ACMD 主导 |
| crossing | 1 | 4 | 59 | gated ACMD 多数更好，但要防身份交换 |
| near_parallel | 14 | 3 | 47 | 不能硬切 gated ACMD |
| local_jump | 1 | 6 | 57 | gated ACMD 多数更好，但仍需 jump 专项指标 |
| tangent_or_overlap | 5 | 1 | 58 | 多数可用 gated ACMD |

selector 试训结果：

- v1 使用类别均衡，分类准确率尚可，但会过度选择少数类，验证 MAE 反而变差。
- v2 取消类别均衡，验证准确率约 0.87，selected regret 约 0.038 Hz。
- 但 v2 验证 selected MAE 约 3.95 Hz，仍略差于“永远选择 gated ACMD”的 3.93 Hz。

因此当前 selector 不能接管默认推理，只能作为诊断工具。下一步应增加更大规模、更困难、更均衡的数据，特别是 near_parallel、crossing、local_jump 的失败样本；selector 的目标也应从分类准确率转为直接最小化 oracle regret。

### 8.3 hard-mined oracle 与 regret selector 更新

已继续扩大 oracle 候选数据，新增 `acmd_candidate_oracle_p35_hard_v2`。方法是：

- 普通场景每类保留 256 条样本。
- 对 `near_parallel`、`crossing`、`local_jump` 先生成 6 倍候选池。
- 优先保留 `gated_acmd` 不是 oracle 最优的失败样本。
- 再补充 gated 优势很小的近似平局样本。

hard-mined 数据的 oracle 分布如下：

| 场景 | initial 最优 | pure ACMD 最优 | gated ACMD 最优 | 说明 |
|---|---:|---:|---:|---|
| linear | 0 | 0 | 256 | 简单场景 gated 稳定胜出 |
| quadratic | 7 | 3 | 246 | gated 主导 |
| cubic | 4 | 4 | 248 | gated 主导 |
| sinusoidal_fm | 2 | 4 | 250 | gated 主导 |
| crossing | 6 | 69 | 181 | 已挖出较多 pure ACMD 更优样本 |
| near_parallel | 226 | 30 | 0 | hard mining 专门保留 gated 失败样本 |
| local_jump | 21 | 101 | 134 | 三路候选都有价值 |
| tangent_or_overlap | 18 | 18 | 220 | gated 主导但有回退样本 |

selector 也已从“分类准确率优先”改为“oracle regret 优先”。新损失为：

`Loss = ce_weight * CE + regret_weight * mean(sum(softmax(logits / T) * candidate_mae) - oracle_mae)`

其中 `candidate_mae` 是 `initial / pure ACMD / gated ACMD` 三路候选对真实 IF 的 oracle MAE。这样训练目标直接对应“选错候选会多损失多少 Hz”，而不是只看类别标签是否一致。

最新 `acmd_selector_p35_regret_guarded_v2` 结果：

| 数据 | gated baseline (Hz) | selector selected (Hz) | oracle (Hz) | selected regret (Hz) | 结论 |
|---|---:|---:|---:|---:|---|
| hard 验证集 | 4.036 | 3.993 | 3.963 | 0.029 | selector 已优于永远 gated |
| 普通 held-out | 3.892 | 3.903 | 3.875 | 0.028 | 直接 selector 略差于永远 gated |
| 普通 held-out + guarded 0.95 | 3.892 | 3.887 | 3.875 | 0.011 | 高置信回退策略优于永远 gated |

因此当前最稳推理策略更新为：

- 默认仍选择 `gated_acmd`，因为它在普通分布上最强。
- 若 selector 对 `initial` 或 `physics_acmd` 的置信度超过 0.95，则允许回退。
- 在 hard-mined 或离线诊断场景，可降低阈值到 0.5 - 0.7，以便更积极地捕捉 ACMD 失败样本。
- 后续进入真实信号前，selector 应继续补充真实/半真实难例，而不是只依赖仿真 oracle。

## 9. 阶段性结论

ACMD 方法值得保留。纯 ACMD 已经能稳定改善 IF，是一个可靠的物理基线；ACMD + 门控残差头具备进一步提升 IF 精度的能力，但如果没有身份保护，会在 near_parallel 和 crossing 中带来轨迹交换风险。

因此下一步不应继续追求单个统一模型，而应把 ACMD 作为 Stage2 的“物理候选生成器”和“可控精修器”：

- 用纯 ACMD 提供稳定基线。
- 用激进 gated ACMD 攻简单场景的精度。
- 用保护 gated ACMD 守 crossing / near_parallel 身份。
- 用 jump-aware gated ACMD 避免 local_jump 边界拖尾。
- 用 selector / error predictor 决定什么时候使用哪一路。

这样更符合当前项目的多候选、可解释、分场景推进路线，也更适合后续进入真实信号验证。
