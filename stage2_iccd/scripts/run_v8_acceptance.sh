#!/usr/bin/env bash
# v8 四尺度中段专家验收链（第一段）：导出 → 选择器训练 → 阈值扫描 → 冻结/新鲜种子评估。
# 与 run_takeover_selector.sh 同协议：阈值只在验证种子 20260812 上选，测试种子只报告。
# 通过门槛后才人工触发第二段（pipeline 等价验证 + 数据2 回归）。
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
ACT="1 2 3 4 5 6"
V3=stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt
V8=stage2_iccd/runs/active_count_1to6_middle_v8_4scale/latest.pt
OUT=stage2_iccd/runs/takeover
mkdir -p $OUT

$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V8 --evaluation-seed 20260811 --scenarios $SCEN --active-components $ACT --batches 16 --batch-size 20 --output $OUT/export_train_v3v8.npz > $OUT/export_train_v3v8.log 2>&1
echo "EXPORT_TRAIN_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V8 --evaluation-seed 20260812 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_val_v3v8.npz > $OUT/export_val_v3v8.log 2>&1
echo "EXPORT_VAL_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V8 --evaluation-seed 20260817 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_frozen_v3v8.npz > $OUT/export_frozen_v3v8.log 2>&1
echo "EXPORT_FROZEN_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V8 --evaluation-seed 20260823 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_fresh_v3v8.npz > $OUT/export_fresh_v3v8.log 2>&1
echo "EXPORT_FRESH_EXIT=$?"

$PY -m stage2_iccd.train_takeover_selector train --train-npz $OUT/export_train_v3v8.npz --val-npz $OUT/export_val_v3v8.npz --out $OUT/selector_v3v8.pt --epochs 200 > $OUT/selector_train_v3v8.log 2>&1
echo "SELECTOR_TRAIN_EXIT=$?"
$PY -m stage2_iccd.train_takeover_selector sweep --selector $OUT/selector_v3v8.pt --val-npz $OUT/export_val_v3v8.npz > $OUT/selector_sweep_v3v8.json 2>&1
echo "SWEEP_EXIT=$?"

# 冻结/新鲜种子 @ T=0.5（与 v3v4 同阈值，直接可比；若扫描另有所需再补评）
$PY -m stage2_iccd.train_takeover_selector eval --selector $OUT/selector_v3v8.pt --npz $OUT/export_frozen_v3v8.npz --threshold 0.5 > $OUT/selector_eval_frozen_v3v8.json 2>&1
echo "EVAL_FROZEN_EXIT=$?"
$PY -m stage2_iccd.train_takeover_selector eval --selector $OUT/selector_v3v8.pt --npz $OUT/export_fresh_v3v8.npz --threshold 0.5 > $OUT/selector_eval_fresh_v3v8.json 2>&1
echo "EVAL_FRESH_EXIT=$?"

echo V8_ACCEPTANCE_PART1_DONE
