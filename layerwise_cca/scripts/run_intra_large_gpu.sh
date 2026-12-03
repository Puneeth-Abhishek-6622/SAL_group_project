#!/usr/bin/env bash
# CCA-intra for the large models on the GPU (lwcca.pwcca_torch), alongside the CPU run started by
# run_all_large.sh. Outputs results/intra/<variant>_gpu*.csv; see docs/09_large_models.md.
cd "$(dirname "$0")/.."
PY=/home/spl-domain/anaconda3/envs/puneeth-experiments/bin/python
LOG=/home/spl-domain/puneeth_fastdata/unattended.log
for v in wav2vec2_large hubert_large; do
  (
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      $PY -u scripts/03_run_cca.py --exp intra --variant $v --device cuda --out-suffix _gpu > logs/cca_intra_${v}_gpu.log 2>&1
    echo "$(date '+%a %d %H:%M') D: GPU intra $v finished (exit $?)" >> $LOG
  ) &
done
wait
