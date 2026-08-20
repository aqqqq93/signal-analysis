#!/usr/bin/env bash
# v6 hierarchical model evaluation: standalone (no middle specialist) vs baselines.
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
V6=stage2_iccd/runs/active_count_1to6_hier_v6/latest.pt
COMMON="--scenarios $SCEN --active-components 1 2 3 4 5 6 --batches 8 --batch-size 10"
OUT=stage2_iccd/runs/c2_matrix
mkdir -p $OUT

# frozen seed 20260817 —— 注意：eval 数据分布来自 checkpoint 内嵌的 data 配置，
# v6 自带 missing_order/intermittent 开关，因此这两组跑的是增强分布；
# 与冻结盲测同分布的可比口径需用 --data-overrides-json 关闭开关（见 frozen_v6_legacy）。
$PY -m stage2_iccd.eval_active_count --checkpoint $V6 --evaluation-seed 20260817 $COMMON --output-dir $OUT/frozen_v6 > $OUT/frozen_v6.log 2>&1
# fresh seed 20260823, legacy distribution
$PY -m stage2_iccd.eval_active_count --checkpoint $V6 --evaluation-seed 20260823 $COMMON --output-dir $OUT/fresh_v6 > $OUT/fresh_v6.log 2>&1
# fresh seed 20260823, enriched distribution
OVR='{"missing_order_probability": 0.5, "intermittent_probability": 0.30}'
$PY -m stage2_iccd.eval_active_count --checkpoint $V6 --evaluation-seed 20260823 --data-overrides-json "$OVR" $COMMON --output-dir $OUT/fresh_enriched_v6 > $OUT/fresh_enriched_v6.log 2>&1

echo V6_MATRIX_DONE
