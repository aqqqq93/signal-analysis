#!/usr/bin/env bash
# G6: v9 难例专家验收链第一段——v3v9 导出（5 种子，含 TF）→ 合并 → 五路选择器训练+val 扫描。
set -x
cd "/d/signal analysis"
export PYTHONPATH="stage2_iccd/src;ifnet_stage1/src"
PY=./.venv_ifnet/Scripts/python.exe
SCEN="harmonic_order weak_harmonic close_order acoustic_multitone interleaved_crossing intermittent_weak"
ACT="1 2 3 4 5 6"
V3=stage2_iccd/runs/active_count_1to6_hard_reject_v3/latest.pt
V9=stage2_iccd/runs/active_count_1to6_hardboost_v9/latest.pt
OUT=stage2_iccd/runs/takeover

$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V9 --evaluation-seed 20260811 --scenarios $SCEN --active-components $ACT --batches 16 --batch-size 20 --output $OUT/export_tf_train_v3v9.npz > $OUT/export_tf_train_v3v9.log 2>&1
echo "V9_TRAIN_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V9 --evaluation-seed 20260813 --scenarios $SCEN --active-components $ACT --batches 16 --batch-size 20 --output $OUT/export_tf_train2_v3v9.npz > $OUT/export_tf_train2_v3v9.log 2>&1
echo "V9_TRAIN2_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V9 --evaluation-seed 20260812 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_tf_val_v3v9.npz > $OUT/export_tf_val_v3v9.log 2>&1
echo "V9_VAL_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V9 --evaluation-seed 20260817 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_tf_frozen_v3v9.npz > $OUT/export_tf_frozen_v3v9.log 2>&1
echo "V9_FROZEN_EXIT=$?"
$PY -m stage2_iccd.export_takeover_data --checkpoint $V3 --middle-checkpoint $V9 --evaluation-seed 20260823 --scenarios $SCEN --active-components $ACT --batches 8 --batch-size 10 --output $OUT/export_tf_fresh_v3v9.npz > $OUT/export_tf_fresh_v3v9.log 2>&1
echo "V9_FRESH_EXIT=$?"

# 合并双训练种子
$PY - <<'EOF'
import numpy as np
OUT = 'stage2_iccd/runs/takeover'
keys = ['probs_primary','probs_middle','tf_primary','tf_middle','labels','scenario','active_components','kind']
a = np.load(rf'{OUT}/export_tf_train_v3v9.npz', allow_pickle=True)
b = np.load(rf'{OUT}/export_tf_train2_v3v9.npz', allow_pickle=True)
merged = {k: np.concatenate([a[k], b[k]], axis=0) for k in keys}
np.savez_compressed(rf'{OUT}/export_tfx_v3v9.npz', **merged)
print('v3v9 merged:', merged['labels'].shape[0])
EOF
echo "MERGE_EXIT=$?"

# 五路选择器（成员顺序 v3,v4,v5,v8,v9）训练 + val 扫描
$PY -m stage2_iccd.train_multiway_selector train --npz $OUT/export_tfx_v3v4.npz $OUT/export_tfx_v3v5.npz $OUT/export_tfx_v3v8.npz $OUT/export_tfx_v3v9.npz --val-npz $OUT/export_tf_val_v3v4.npz $OUT/export_tf_val_v3v5.npz $OUT/export_tf_val_v3v8.npz $OUT/export_tf_val_v3v9.npz --out $OUT/selector5tf_v3v4v5v8v9 --epochs 200 > $OUT/selector5tf_train.log 2>&1
echo "SEL5_TRAIN_EXIT=$?"
$PY -m stage2_iccd.train_multiway_selector sweep --selector $OUT/selector5tf_v3v4v5v8v9_mlp.pt --npz $OUT/export_tf_val_v3v4.npz $OUT/export_tf_val_v3v5.npz $OUT/export_tf_val_v3v8.npz $OUT/export_tf_val_v3v9.npz > $OUT/selector5tf_sweep_val_mlp.json 2>&1
echo "SEL5_SWEEP_EXIT=$?"

echo G6_V9_CHAIN_DONE
