#!/usr/bin/env bash
# Takeover selector: export softmax datasets (v3+v4 / v3+v5 x 4 seeds) + train selectors.
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
ACT="1 2 3 4 5 6"
V3=stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt
V4=stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt
V5=stage2_iccd/runs/active_count_1to6_middle_v5/latest.pt
OUT=stage2_iccd/runs/takeover
mkdir -p $OUT

for MID_NAME in v4 v5; do
  MID=$(eval echo \$${MID_NAME^^})
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $MID --evaluation-seed 20260811 --scenarios $SCEN --active-components $ACT --batches 16 --batch-size 20 --output $OUT/export_train_v3${MID_NAME}.npz > $OUT/export_train_v3${MID_NAME}.log 2>&1
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $MID --evaluation-seed 20260812 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_val_v3${MID_NAME}.npz > $OUT/export_val_v3${MID_NAME}.log 2>&1
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $MID --evaluation-seed 20260817 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_frozen_v3${MID_NAME}.npz > $OUT/export_frozen_v3${MID_NAME}.log 2>&1
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $MID --evaluation-seed 20260823 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_fresh_v3${MID_NAME}.npz > $OUT/export_fresh_v3${MID_NAME}.log 2>&1
  $PY -m stage2_iccd.train_takeover_selector train --train-npz $OUT/export_train_v3${MID_NAME}.npz --val-npz $OUT/export_val_v3${MID_NAME}.npz --out $OUT/selector_v3${MID_NAME}.pt --epochs 200 > $OUT/selector_train_v3${MID_NAME}.log 2>&1
  $PY -m stage2_iccd.train_takeover_selector sweep --selector $OUT/selector_v3${MID_NAME}.pt --val-npz $OUT/export_val_v3${MID_NAME}.npz > $OUT/selector_sweep_v3${MID_NAME}.json 2>&1
done
echo TAKEOVER_DONE
