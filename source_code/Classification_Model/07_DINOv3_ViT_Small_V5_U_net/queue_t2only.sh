#!/bin/bash
# U-Net trained on T2 only (as the team's nnU-Net and RF-DETR: fold k "training" T2 scans), best.pt,
# then the full V5 chain, in its own root so earlier results stay untouched.
# Waits for the best-checkpoint chain (queue_best.log) to finish first: one GPU job at a time.
cd "$(dirname "$0")"
export E2E_OUT='D:\spine-runs\e2e_t2only' E2E_SEG_CKPT=best E2E_SEG_SEQS=t2 PYTHONIOENCODING=utf-8 PYTHONUTF8=1 PYTHONUNBUFFERED=1
P=/c/Users/User/anaconda3/envs/ci7104-dino/python.exe
PREV=/d/spine-runs/e2e_best/queue_best.log
B1='D:\spine-runs\e2e_b0_v6\v5_retrain\b1_ref\cv_5fold'
step() { echo "=== $(date +%m-%d\ %H:%M) $*"; "$@" || { echo "=== $(date +%m-%d\ %H:%M) FAILED: $*"; exit 1; }; }
until grep -q "ALL DONE\|FAILED" "$PREV"; do sleep 30; done
echo "=== $(date +%m-%d\ %H:%M) previous chain finished; starting T2-only chain"
for k in 1 2 3 4 5; do step $P seg_folds.py train $k 100; done
for k in 1 2 3 4 5; do step $P seg_folds.py predict $k; done
for part in dev test; do step $P -c "import run_e2e_v5, run_e2e_5fold as R; R.step_cache('$part')"; done
for part in dev test; do step $P run_e2e_v5.py infer $part; step $P run_e2e_v5.py eval $part; done
for part in dev test; do
  E2E_V5_CKPT="$B1" E2E_V5_TAG=b1_ref step $P run_e2e_v5.py infer $part
  E2E_V5_CKPT="$B1" E2E_V5_TAG=b1_ref step $P run_e2e_v5.py eval $part
done
step $P level_oracle_v5.py
step $P v5_train.py pred
for part in dev test; do
  E2E_V5_CKPT='D:\spine-runs\e2e_t2only\v5_retrain\pred\cv_5fold' E2E_V5_TAG=pred step $P run_e2e_v5.py infer $part
  E2E_V5_CKPT='D:\spine-runs\e2e_t2only\v5_retrain\pred\cv_5fold' E2E_V5_TAG=pred step $P run_e2e_v5.py eval $part
done
echo "=== $(date +%m-%d\ %H:%M) ALL DONE"
