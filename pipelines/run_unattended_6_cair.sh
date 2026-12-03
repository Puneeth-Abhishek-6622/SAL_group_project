#!/bin/bash
# Batch 6 on the cair server (14 Nov 2026): gap G3. Runs ALONE on the 12 GB GPU, with the original batch size 32.
#   bash on_cair.sh bash run_unattended_6_cair.sh
# Why not beside another job with a smaller batch (measured 14 Nov): for wav2vec2-base the amount of padding in a
# batch changes the features. The stored 15k dev-best checkpoint of layer 7 scores test acc 0.347 at test batch 32
# (the setting of all base results), 0.392 at batch 8 and 0.420 at batch 1. Training and testing must therefore keep
# batch 32, which needs > 4.7 GB and does not fit beside a large-model run (7.5 GB) without out-of-memory batch skips.
# Step 1: wav2vec2_base SLURP-scenario layer 10 stopped at step 8000 of 15000 on 31 Oct (crash at the dev pass) but was
#         tested and counted as finished (test acc 0.199). It is resumed from states-7750.ckpt to 15000 and re-tested;
#         the old result files are kept in downstream/results_superseded/. G3 needs its states-15000.ckpt.
# Step 2: G3, every layer 15k -> 50k steps (downstream/run_slurp_long.sh), then one retry pass for missing metrics.
W=/mnt/storage/puneeth/sal_project_experiments
F=/home/spl-domain/puneeth_fastdata
LOG=$F/unattended.log
say() { echo "$(date '+%a %d %H:%M') $*" >> "$LOG"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

rel=slurp_scenario/wav2vec2_base/layer_10; dir=$F/downstream_runs/$rel; res=$W/downstream/results/$rel
if [[ ! -f $dir/states-15000.ckpt ]]; then
  old=$W/downstream/results_superseded/slurp_scenario/wav2vec2_base/layer_10_stopped_step8000
  if [[ ! -d $old ]]; then mkdir -p "$(dirname $old)" && mv $res $old; fi
  say "BATCH 6 (cair): completing $rel (stopped at step 8000) to 15000"
  bash $W/downstream/run_downstream_base.sh one slurp_scenario wav2vec2_base 10 >> $F/downstream_q6_long.log 2>&1
  say "BATCH 6 (cair): $rel done: $(head -n 1 $res/test_result.txt 2>/dev/null) (before: test acc 0.1988 at step 8000)"
fi

say "BATCH 6 (cair) started: G3 wav2vec2_base slurp_scenario 15k -> 50k"
for pass in 1 2; do
  bash $W/downstream/run_slurp_long.sh slurp_scenario wav2vec2_base >> $F/downstream_q6_long.log 2>&1
  bad=0
  for l in 0 1 2 3 4 5 6 7 8 9 10 11 12 all; do f=$W/downstream/results_long/slurp_scenario/wav2vec2_base/layer_$l/test_result.txt
    grep -q -i acc "$f" 2>/dev/null || { rm -f "$f"; bad=$((bad + 1)); }; done
  (( bad == 0 )) && break; say "BATCH 6 (cair): pass $pass left $bad layer(s) without a test metric"
done
say "BATCH 6 (cair) FINISHED; OOM-skipped batches per layer: $(for d in $F/downstream_runs_long/slurp_scenario/wav2vec2_base/layer_*; do echo -n "${d##*layer_}=$(grep -a -c 'CUDA out of memory' $d/train.log) "; done)"
