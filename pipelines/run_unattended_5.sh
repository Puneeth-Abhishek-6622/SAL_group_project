#!/bin/bash
# Batch 5 (10 Nov 2026): downstream for the large models (layer subsets in run_downstream_base.sh layers_for).
#   Q0: ASR                      wav2vec2_large, hubert_large
#   Q1: PR, then SLURP-scenario, then SLURP-action (lowest priority; may be cut for time)
#   then: re-evaluate any large-model run whose test_result.txt has no metric.
W=/mnt/storage/puneeth/sal_project_experiments
F=/home/spl-domain/puneeth_fastdata
S=$W/downstream/run_downstream_base.sh
LOG=$F/unattended.log
say() { echo "$(date '+%a %d %H:%M') $*" >> "$LOG"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODELS="wav2vec2_large hubert_large"

say "BATCH 5 started (large-model downstream)"
( TASKS="asr" bash $S queue > $F/downstream_q5_asr.log 2>&1; say "Q0 large ASR queue finished (exit $?)" ) &
( TASKS="pr slurp_scenario slurp_action" bash $S queue > $F/downstream_q5_pr_slurp.log 2>&1; say "Q1 large PR+SLURP queue finished (exit $?)" ) &
wait

for f in $W/downstream/results/*/*_large/layer_*/test_result.txt; do
  grep -q -E "test (per|wer|acc)|test-clean (per|wer|uer)|wer|acc" "$f" && continue
  rel=${f#$W/downstream/results/}; rel=${rel%/test_result.txt}
  IFS=/ read -r task model layer <<< "$rel"
  say "re-evaluating $task $model ${layer#layer_} (no metric in test_result.txt)"
  rm -f "$f"; bash $S one "$task" "$model" "${layer#layer_}" >> "$LOG" 2>&1
done
say "BATCH 5 FINISHED"
