# ACMD Safety Selector 优化总结

更新时间：2026-07-24

## 1. 本轮优化目标

本轮优化不是继续把 ACMD 做成默认主分支，而是把它放进一个更稳的候选选择框架中。原因是：ACMD 在简单信号上能降低 IF 误差，但在 near_parallel、crossing、local_jump 这三类场景里，存在身份交换、跳变拖尾或局部误判风险。

因此本轮优先级是：

1. 将 selector 从“分类准确率优先”改为“oracle regret 最小化优先”。
2. 将 oracle 目标从单纯 IF MAE 扩展为 safety score。
3. 扩大候选训练集，加入 normal、hard-mined、stress 三类样本。
4. 评估 selector 在 normal/hard/stress 三种分布下是否优于“永远选择 gated ACMD”。

## 2. Safety Score 如何定义

原先 oracle 只看三路候选的 IF MAE：

- `initial`：不使用 ACMD，保留初始 IF。
- `physics_acmd`：纯 ACMD 物理更新。
- `gated_acmd`：带门控和残差头的 ACMD 更新。

新版本保留原始 MAE 字段，同时新增 safety score：

`safety_score = IF_MAE + 0.75 * identity_excess + 0.25 * jump_band_mae + 0.75 * small_gap_identity_risk`

各项含义如下：

- `IF_MAE`：允许分量排列匹配后的平均 IF 误差。
- `identity_excess`：直接按真实槽位计算的误差减去允许交换后的误差。该值越大，越说明候选可能通过身份交换获得较低 MAE。
- `jump_band_mae`：local_jump 跳变中心附近的 IF 误差，用来防止 ACMD 把突变抹平成斜坡。
- `small_gap_identity_risk`：在分量距离很近时放大身份风险，主要保护 near_parallel 和 crossing。

这样 selector 学到的目标不再是“哪个候选重构残差小”，也不只是“哪个候选平均 MAE 小”，而是“哪个候选对后续 ICCD 分解更安全”。

## 3. 已完成的代码改动

新增或更新的主要文件：

- `stage2_iccd/src/stage2_iccd/export_acmd_candidates.py`
  - 新增 `oracle_best_safety`。
  - 新增 `initial/physics/gated_safety_score_hz`。
  - 新增 `*_identity_excess_hz`、`*_direct_mae_hz`、`*_jump_band_mae_hz`。
  - 支持 `--oracle-target safety`。
  - 支持 `--snr-db-min/max`、`--noise-types-json`、`--scenario-params-json`，用于生成 stress 数据。
- `stage2_iccd/src/stage2_iccd/train_acmd_selector.py`
  - 支持多个 CSV 混合训练。
  - 支持 `--target safety`。
  - 训练损失从 MAE regret 扩展为 safety cost regret。
  - 评估同时报告真实 MAE 和 safety cost。
- `stage2_iccd/src/stage2_iccd/eval_acmd_selector.py`
  - 新增独立评估脚本。
  - 支持对同一个 selector 分别评估 normal、hard、stress。
  - 支持按场景拆分输出。
- `stage2_iccd/src/stage2_iccd/train_acmd_unrolled.py`
  - `make_sim_config` 透传 `noise_types` 和 `scenario_params`，用于压力仿真。

## 4. 新导出的候选数据

本轮重新导出三类 oracle 候选数据：

| 数据集 | 路径 | 样本规模 | 作用 |
|---|---|---:|---|
| normal | `stage2_iccd/runs/acmd_candidate_safety_normal_v1` | 160 每类，共 1280 | 常规仿真分布 |
| hard-mined | `stage2_iccd/runs/acmd_candidate_safety_hard_v1` | 160 每类，共 1280 | 放大 near_parallel/crossing/local_jump 中 ACMD 失败样本 |
| stress | `stage2_iccd/runs/acmd_candidate_safety_stress_v1` | 80 每类，共 640 | 低 SNR、有色/脉冲/趋势噪声、更强 local_jump 和复杂 sinusoidal_fm |

训练时将 normal CSV 重复一次，与 hard 和 stress 混合，比例约为 normal 57%、hard 29%、stress 14%。

## 5. Safety Selector 训练结果

训练输出：

- 模型路径：`stage2_iccd/runs/acmd_selector_safety_mixed_v1/selector.pt`
- 训练目标：`--target safety`
- 损失：`0.10 * CE + 1.0 * safety_regret`
- 训练步数：2200
- hidden size：64

混合验证集最终结果：

| 指标 | 数值 |
|---|---:|
| accuracy | 0.879 |
| gated ACMD MAE | 3.968 Hz |
| selected MAE | 3.961 Hz |
| guarded@0.95 MAE | 3.959 Hz |
| oracle MAE | 3.933 Hz |
| gated safety cost | 4.107 |
| guarded@0.95 safety cost | 4.098 |
| oracle safety cost | 4.072 |

结论：内部混合验证中，selector 已经优于“永远 gated ACMD”，但仍未接近 oracle 上限。

## 6. 独立评估结果

### 6.1 Overall 对比

| 数据集 | 阈值 | gated MAE | selected MAE | guarded MAE | oracle MAE | gated cost | guarded cost | switch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 0.95 | 3.914 | 3.906 | 3.907 | 3.893 | 4.050 | 4.043 | 21 |
| normal | 0.80 | 3.914 | 3.906 | 3.904 | 3.893 | 4.050 | 4.039 | 34 |
| normal | 0.50 | 3.914 | 3.906 | 3.906 | 3.893 | 4.050 | 4.041 | 59 |
| hard | 0.95 | 4.050 | 4.009 | 4.028 | 3.982 | 4.191 | 4.169 | 43 |
| hard | 0.80 | 4.050 | 4.009 | 4.019 | 3.982 | 4.191 | 4.160 | 78 |
| hard | 0.50 | 4.050 | 4.009 | 4.010 | 3.982 | 4.191 | 4.151 | 137 |
| stress | 0.95 | 3.998 | 3.992 | 3.993 | 3.969 | 4.136 | 4.131 | 9 |
| stress | 0.80 | 3.998 | 3.992 | 3.988 | 3.969 | 4.136 | 4.126 | 18 |
| stress | 0.50 | 3.998 | 3.992 | 3.992 | 3.969 | 4.136 | 4.130 | 33 |

主要结论：

- normal：guarded@0.8 最优，MAE 从 3.914 降到 3.904。
- hard：直接 selector 或低阈值更优，guarded@0.5 基本接近 direct selector，MAE 从 4.050 降到 4.010。
- stress：guarded@0.8 最优，MAE 从 3.998 降到 3.988。

## 7. 难场景表现

使用 guarded@0.8 作为折中阈值，各关键场景如下：

| 数据集 | 场景 | gated MAE | guarded MAE | selected MAE | oracle MAE | 结论 |
|---|---|---:|---:|---:|---:|---|
| normal | crossing | 3.835 | 3.835 | 3.835 | 3.832 | 未破坏 crossing |
| normal | near_parallel | 4.440 | 4.376 | 4.396 | 4.338 | 有明显改善 |
| normal | local_jump | 3.816 | 3.814 | 3.813 | 3.806 | 小幅改善 |
| normal | sinusoidal_fm | 3.825 | 3.825 | 3.825 | 3.820 | 基本不变 |
| hard | crossing | 4.027 | 4.027 | 4.027 | 4.016 | 未破坏 crossing |
| hard | near_parallel | 5.064 | 4.835 | 4.760 | 4.623 | 大幅改善但仍是短板 |
| hard | local_jump | 3.920 | 3.912 | 3.904 | 3.883 | 有改善 |
| hard | sinusoidal_fm | 3.836 | 3.836 | 3.836 | 3.835 | 基本不变 |
| stress | crossing | 3.944 | 3.944 | 3.944 | 3.931 | 未破坏 crossing |
| stress | near_parallel | 4.334 | 4.288 | 4.292 | 4.233 | 有改善 |
| stress | local_jump | 3.932 | 3.923 | 3.917 | 3.909 | 有改善 |
| stress | sinusoidal_fm | 3.929 | 3.929 | 3.929 | 3.896 | 仍未抓住 physics 更优样本 |

## 8. 当前结论

本轮 P3.5 的核心目标已经完成：

1. ACMD 不再作为无条件默认输出，而是作为三路候选之一。
2. selector 从分类准确率目标改成 safety regret 目标。
3. 新 oracle 显式考虑身份交换和 local_jump 跳变带误差。
4. normal、hard、stress 三类数据上，selector 均能优于“永远 gated ACMD”。
5. crossing 没有被 selector 破坏，目前仍基本保持 gated ACMD 输出。

但还不能说 selector 已经完全成熟：

- hard near_parallel 虽然从 5.064 Hz 改到 4.760 Hz，但距离 oracle 4.623 Hz 仍有差距。
- stress sinusoidal_fm 中有一部分 physics ACMD 更优样本，当前 selector 没有有效切换。
- crossing 当前策略偏保守，几乎不切换，这保证安全，但也说明它尚未学会利用 crossing 中少量 physics 更优样本。

## 9. 推荐推理策略

当前最稳策略：

- 默认使用 `gated_acmd`。
- 常规 normal/stress 推理建议使用 guarded selector，阈值 0.8。
- 离线诊断或 hard-mined 场景可使用阈值 0.5，甚至直接使用 selected 分支。
- 对 crossing 保持保守策略，除非后续加入更强身份验证，否则不要让 selector 大幅切换。
- 对 local_jump 继续保留 jump-mask 保护，不允许 ACMD 在跳变中心强行更新。

## 10. 下一步优化方向

优先级建议如下：

1. 继续攻 near_parallel：增加更低 gap、更弱第二分量、更接近重合的 hard 样本，并加入 peak-ridge separation 特征。
2. 改进 sinusoidal_fm stress：加入 ACMD 更新前后曲率周期一致性特征，让 selector 能识别 physics ACMD 更优的高频调制样本。
3. 给 crossing 加身份验证特征：候选 IF 与 Stage1 heatmap ridge 的互相关偏移、crossing 前后速度方向一致性。
4. 将 selector 接入 P2.5 pipeline，但必须加开关，例如 `use_acmd_selector=false` 默认关闭，验证通过后再启用。
5. 真实信号阶段仍然先固定 Stage1，不要直接端到端解冻。

总体判断：ACMD safety selector 已经达到“可作为受控候选选择器继续集成”的水平，但还不适合无保护地替代原 P2.5 主路径。
