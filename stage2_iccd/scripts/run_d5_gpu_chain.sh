#!/usr/bin/env bash
# D5 GPU 链：先跑数据2回归（接管选择器配置），再跑 v7 四尺度评估矩阵。
# 串行避免 GPU 争用；各步退出码单独打点，不用 set -e。
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe

# 1) 数据2 回归：v3 + v4 + selector_v3v4 @ T=0.5（验收项：已知K 5/5 不回退）
$PY -m stage2_iccd.eval_adaptive_set2 \
  --config stage2_iccd/configs/real_signal_set2_validation.json \
  --active-checkpoint stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt \
  --middle-active-checkpoint stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt \
  --takeover-selector stage2_iccd/runs/takeover/selector_v3v4.pt \
  --takeover-threshold 0.5 \
  --output-dir stage2_iccd/runs/adaptive_set2_selector_v3v4 \
  > stage2_iccd/runs/adaptive_set2_selector_v3v4.log 2>&1
echo "SET2_SELECTOR_EXIT=$?"

# 2) v7 四尺度层次化模型评估矩阵（冻结/新鲜种子 × legacy/内嵌增强分布）
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
V7=stage2_iccd/runs/active_count_1to6_hier_v7_4scale/latest.pt
COMMON="--scenarios $SCEN --active-components 1 2 3 4 5 6 --batches 8 --batch-size 10"
OUT=stage2_iccd/runs/d_matrix_v7
mkdir -p $OUT
LEG='{"missing_order_probability": 0.0, "intermittent_probability": 0.0}'

# 冻结种子 + legacy：与冻结盲测基线（49.06/36.82/OOD100）同分布可比口径
$PY -m stage2_iccd.eval_active_count --checkpoint $V7 --evaluation-seed 20260817 --data-overrides-json "$LEG" $COMMON --output-dir $OUT/frozen_legacy_v7 > $OUT/frozen_legacy_v7.log 2>&1
echo "V7_FROZEN_LEGACY_EXIT=$?"
# 冻结种子 + 内嵌增强分布
$PY -m stage2_iccd.eval_active_count --checkpoint $V7 --evaluation-seed 20260817 $COMMON --output-dir $OUT/frozen_enriched_v7 > $OUT/frozen_enriched_v7.log 2>&1
echo "V7_FROZEN_ENRICHED_EXIT=$?"
# 新鲜种子 + legacy
$PY -m stage2_iccd.eval_active_count --checkpoint $V7 --evaluation-seed 20260823 --data-overrides-json "$LEG" $COMMON --output-dir $OUT/fresh_legacy_v7 > $OUT/fresh_legacy_v7.log 2>&1
echo "V7_FRESH_LEGACY_EXIT=$?"
# 新鲜种子 + 内嵌增强分布
$PY -m stage2_iccd.eval_active_count --checkpoint $V7 --evaluation-seed 20260823 $COMMON --output-dir $OUT/fresh_enriched_v7 > $OUT/fresh_enriched_v7.log 2>&1
echo "V7_FRESH_ENRICHED_EXIT=$?"

echo D5_CHAIN_DONE
