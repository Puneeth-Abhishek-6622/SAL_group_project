#!/usr/bin/env bash
# Phase 2 pipeline: large models (24 layers, 1024-d) on clean dev-clean, same samples and settings as the
# base run (revision 3). Reuses data/samples and the shared mel features. See docs/09_large_models.md.
# Usage: bash scripts/run_all_large.sh [--skip-extract]
set -euo pipefail
PY=/home/spl-domain/anaconda3/envs/puneeth-experiments/bin/python
VARIANTS="wav2vec2_large hubert_large"
cd "$(dirname "$0")/.."
mkdir -p logs

if [[ "${1:-}" != "--skip-extract" ]]; then
  for v in $VARIANTS; do
    $PY -u scripts/02_extract_representations.py --variant "$v" > "logs/extract_$v.log" 2>&1
    echo "extracted $v"
  done
fi

# intra is the slowest (1024-d on both sides), so it runs on its own worker per model.
for v in $VARIANTS; do
  for chain in "intra" "phone word mel"; do
    (
      for e in $chain; do
        OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
          $PY -u scripts/03_run_cca.py --exp "$e" --variant "$v" > "logs/cca_${e}_$v.log" 2>&1 \
          && echo "done cca $e $v" || echo "FAILED cca $e $v"
      done
    ) &
  done
done
wait
$PY scripts/04_plot_results.py --group large
echo ALL_DONE
