#!/bin/bash
# Gap G3 (docs/12_paper_comparison.md): wav2vec2-base SLURP-scenario was still improving at 15k steps
# (dev acc at L7 rising ~0.016 per 2k steps). Continue every layer from its states-15000.ckpt to TOTAL steps,
# in a separate directory, so the original 15k results stay untouched. Same head, optimiser and data.
#   bash run_slurp_long.sh [TASK] [MODEL]      (defaults: slurp_scenario wav2vec2_base; TOTAL=50000)
# EXTRA_O / EVAL_O (14 Nov, cair server): optional extra s3prl overrides for the train / test call. Leave them unset
# for wav2vec2-base: a different batch size changes its results (padding; see run_unattended_6_cair.sh).
set -uo pipefail
W=/mnt/storage/puneeth/sal_project_experiments
FAST=/home/spl-domain/puneeth_fastdata
S3=$W/downstream/s3prl/s3prl
PY=/home/spl-domain/anaconda3/envs/s3prl-downstream/bin/python
export PYTHONPATH=$W/downstream/s3prl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASK=${1:-slurp_scenario}; MODEL=${2:-wav2vec2_base}; TOTAL=${TOTAL:-50000}
SRC=$FAST/downstream_runs; DST=$FAST/downstream_runs_long; OUT=$W/downstream/results_long
cd "$S3"
for layer in ${LAYERS:-0 1 2 3 4 5 6 7 8 9 10 11 12 all}; do
  rel=$TASK/$MODEL/layer_$layer; dir=$DST/$rel; res=$OUT/$rel
  [[ -f "$res/test_result.txt" ]] && { echo "skip $rel (done)"; continue; }
  mkdir -p "$dir" "$res"; t0=$SECONDS
  last=$(ls -v "$dir"/states-*.ckpt 2>/dev/null | tail -n 1)
  if [[ "$(basename "${last:-x}" .ckpt)" != "states-$TOTAL" ]]; then
    if [[ -z "$last" ]]; then   # first start: copy the 15k state (and the 15k best) from the original run
      cp "$SRC/$rel/states-15000.ckpt" "$SRC/$rel/dev-best.ckpt" "$dir"/ || { echo "FAILED copy $rel"; continue; }
      last=$dir/states-15000.ckpt
    fi
    $PY run_downstream.py -m train -e "$last" \
        -o "args.expdir=$dir,,config.runner.total_steps=$TOTAL,,config.runner.save_step=1000${EXTRA_O:+,,$EXTRA_O}" >> "$dir/train.log" 2>&1
  fi
  echo "evaluated checkpoint: dev-best.ckpt" > "$dir/eval_ckpt.txt"
  $PY run_downstream.py -m evaluate -t test -e "$dir/dev-best.ckpt" -o "args.expdir=$dir${EVAL_O:+,,$EVAL_O}" > "$dir/test.log" 2>&1
  grep -a -i -E "test.*acc" "$dir/test.log" | tail -n 3 > "$dir/test_result.txt" || true
  echo "train+test seconds: $((SECONDS - t0)) (steps 15000 -> $TOTAL)" >> "$dir/test_result.txt"
  grep -a '^dev at step' "$dir/log.log" > "$res/dev_curve.txt" 2>/dev/null || true
  cp "$dir"/{test_result.txt,eval_ckpt.txt,train.log,test.log,log.log} "$res"/ 2>/dev/null || true
  echo "done $rel: $(head -n 1 "$dir/test_result.txt")"
done
