#!/usr/bin/env bash
# C2/C3 evaluation matrix: frozen comparability + fresh-seed legacy/enriched + calibration.
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
V3=stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt
V4=stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt
V5=stage2_iccd/runs/active_count_1to6_middle_v5/latest.pt
COMMON="--scenarios $SCEN --active-components 1 2 3 4 5 6 --batches 8 --batch-size 10"
OUT=stage2_iccd/runs/c2_matrix
mkdir -p $OUT

# 1) frozen seed, legacy distribution: v3+v4 baseline (verify vs frozen blind) and v3+v5
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V4 --middle-min-primary-confidence 0.25 --evaluation-seed 20260817 $COMMON --output-dir $OUT/frozen_v3v4 > $OUT/frozen_v3v4.log 2>&1
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V5 --middle-min-primary-confidence 0.25 --evaluation-seed 20260817 $COMMON --output-dir $OUT/frozen_v3v5 > $OUT/frozen_v3v5.log 2>&1

# 2) fresh independent seed 20260823, legacy distribution: v3+v4 vs v3+v5
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V4 --middle-min-primary-confidence 0.25 --evaluation-seed 20260823 $COMMON --output-dir $OUT/fresh_v3v4 > $OUT/fresh_v3v4.log 2>&1
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V5 --middle-min-primary-confidence 0.25 --evaluation-seed 20260823 $COMMON --output-dir $OUT/fresh_v3v5 > $OUT/fresh_v3v5.log 2>&1

# 3) fresh seed 20260823, enriched distribution (missing-order + intermittent on)
OVR='{"missing_order_probability": 0.5, "intermittent_probability": 0.30}'
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V4 --middle-min-primary-confidence 0.25 --evaluation-seed 20260823 --data-overrides-json "$OVR" $COMMON --output-dir $OUT/fresh_enriched_v3v4 > $OUT/fresh_enriched_v3v4.log 2>&1
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V5 --middle-min-primary-confidence 0.25 --evaluation-seed 20260823 --data-overrides-json "$OVR" $COMMON --output-dir $OUT/fresh_enriched_v3v5 > $OUT/fresh_enriched_v3v5.log 2>&1

# 4) calibration seed 20260811 run (legacy distribution, v3+v5) -> per-sample CSV for threshold scan
$PY -m stage2_iccd.eval_active_count --checkpoint $V3 --middle-checkpoint $V5 --middle-min-primary-confidence 0.25 --evaluation-seed 20260811 $COMMON --output-dir $OUT/calib_v3v5 > $OUT/calib_v3v5.log 2>&1

# 5) temperature fit for the primary (v3) on the calibration seed
$PY -m stage2_iccd.calibrate_active_count fit-temperature --checkpoint $V3 --calibration-seed 20260811 --out-json $OUT/v3_temperature.json > $OUT/v3_temperature.log 2>&1

# 6) offline threshold scan on the calibration-seed CSV
$PY -m stage2_iccd.calibrate_active_count scan-thresholds --per-sample-csv $OUT/calib_v3v5/active_count_per_sample.csv --out-json $OUT/threshold_scan_v3v5.json > $OUT/threshold_scan_v3v5.log 2>&1

echo MATRIX_DONE
