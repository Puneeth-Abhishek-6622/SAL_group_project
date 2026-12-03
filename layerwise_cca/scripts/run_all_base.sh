#!/usr/bin/env bash
# Full phase-1 pipeline: base models (+ rand-init), clean dev-clean. See docs/04_experiments.md.
# Usage: bash scripts/run_all_base.sh [--skip-extract]
set -euo pipefail
PY=/home/spl-domain/anaconda3/envs/puneeth-experiments/bin/python
PY_REF=/home/spl-domain/anaconda3/envs/layerwise-ref/bin/python   # pinned librosa 0.9.1 for the prescribed mel
VARIANTS="wav2vec2_base hubert_base wav2vec2_base_randinit hubert_base_randinit"
cd "$(dirname "$0")/.."
mkdir -p logs

if [[ "${1:-}" != "--skip-extract" ]]; then
  $PY scripts/01_prepare_samples.py                 > logs/01_prepare_samples.log 2>&1
  $PY tests/test_pwcca.py                           > logs/test_pwcca.log 2>&1
  $PY tests/test_features.py                        > logs/test_features.log 2>&1
  $PY_REF scripts/02b_reference_mel.py            > logs/extract_mel_ref.log 2>&1
  for v in $VARIANTS; do
    $PY -u scripts/02_extract_representations.py --variant "$v" > "logs/extract_$v.log" 2>&1
    echo "extracted $v"
  done
fi

# One worker per variant, 6 BLAS threads each (24 cores in total).
for v in $VARIANTS; do
  (
    for e in phone word intra mel; do
      OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 \
        $PY -u scripts/03_run_cca.py --exp "$e" --variant "$v" > "logs/cca_${e}_$v.log" 2>&1 \
        && echo "done cca $e $v" || echo "FAILED cca $e $v"
    done
  ) &
done
wait
$PY scripts/04_plot_results.py
echo ALL_DONE
