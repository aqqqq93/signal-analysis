#!/usr/bin/env bash
# G5: 重导出全部种子×全部模型对（含 TF 脊线特征），输出带 _tf 中缀，旧 NPZ 保留。
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
ACT="1 2 3 4 5 6"
V3=stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt
OUT=stage2_iccd/runs/takeover

for MID in v4 v5 v8; do
  case $MID in
    v4) CK=stage2_iccd/runs/active_count_1to6_middle_v4/latest.pt;;
    v5) CK=stage2_iccd/runs/active_count_1to6_middle_v5/latest.pt;;
    v8) CK=stage2_iccd/runs/active_count_1to6_middle_v8_4scale/latest.pt;;
  esac
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $CK --evaluation-seed 20260811 --scenarios $SCEN --active-components $ACT --batches 16 --batch-size 20 --output $OUT/export_tf_train_v3${MID}.npz > $OUT/export_tf_train_v3${MID}.log 2>&1
  echo "TF_${MID}_TRAIN_EXIT=$?"
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $CK --evaluation-seed 20260813 --scenarios $SCEN --active-components $ACT --batches 16 --batch-size 20 --output $OUT/export_tf_train2_v3${MID}.npz > $OUT/export_tf_train2_v3${MID}.log 2>&1
  echo "TF_${MID}_TRAIN2_EXIT=$?"
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $CK --evaluation-seed 20260812 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_tf_val_v3${MID}.npz > $OUT/export_tf_val_v3${MID}.log 2>&1
  echo "TF_${MID}_VAL_EXIT=$?"
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $CK --evaluation-seed 20260817 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_tf_frozen_v3${MID}.npz > $OUT/export_tf_frozen_v3${MID}.log 2>&1
  echo "TF_${MID}_FROZEN_EXIT=$?"
  $PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $CK --evaluation-seed 20260823 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_tf_fresh_v3${MID}.npz > $OUT/export_tf_fresh_v3${MID}.log 2>&1
  echo "TF_${MID}_FRESH_EXIT=$?"
done
echo G5_EXPORTS_DONE
