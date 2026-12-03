#!/usr/bin/env bash
# Phase 3 (8 Nov 2026): layer-wise CCA on degraded input (docs/11_noise.md).
# The model sees the degraded audio; the CCA targets stay clean: phone and word labels from the clean
# alignments, and the clean log-mel (mel_ref). Same samples, folds and eps grid as the clean runs.
# Feature dirs and result files are named <variant>__<condition>, e.g. wav2vec2_base__awgn10.
# Extraction runs on the GPU one at a time; each finished extraction queues its CCA jobs on the CPU,
# at most NWORKERS at once (4 BLAS threads each). Finished results are skipped on a re-run.
# Usage: VARIANTS="wav2vec2_base hubert_base" CONDS="awgn20 awgn10 awgn5 awgn0" EXPS="phone word mel" \
#        NWORKERS=3 bash scripts/run_noise.sh
set -uo pipefail
PY=/home/spl-domain/anaconda3/envs/puneeth-experiments/bin/python
FEAT=/home/spl-domain/puneeth_fastdata/layerwise_cca_features
VARIANTS=${VARIANTS:-wav2vec2_base hubert_base}
CONDS=${CONDS:-awgn20 awgn10 awgn5 awgn0}
EXPS=${EXPS:-phone word mel}
NWORKERS=${NWORKERS:-3}
cd "$(dirname "$0")/.."
mkdir -p logs/noise
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cca() {  # exp name
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    $PY -u scripts/03_run_cca.py --exp "$1" --variant "$2" > "logs/noise/cca_$1_$2.log" 2>&1 \
    && echo "$(date '+%d %H:%M') done cca $1 $2" || echo "$(date '+%d %H:%M') FAILED cca $1 $2"
}

for c in $CONDS; do
  for v in $VARIANTS; do
    n="${v}__${c}"
    if [[ ! -f "$FEAT/$n/summary.json" ]]; then
      if LWCCA_CONDITION=$c $PY -u scripts/02_extract_representations.py --variant "$v" --condition "$c" \
           > "logs/noise/extract_$n.log" 2>&1; then
        echo "$(date '+%d %H:%M') extracted $n"
      else
        echo "$(date '+%d %H:%M') FAILED extract $n"; continue
      fi
    fi
    for e in $EXPS; do
      [[ -f "results/$e/$n.csv" ]] && continue
      while (( $(jobs -rp | wc -l) >= NWORKERS )); do wait -n; done
      cca "$e" "$n" &
    done
  done
done
wait
echo "$(date '+%d %H:%M') NOISE CCA FINISHED"
