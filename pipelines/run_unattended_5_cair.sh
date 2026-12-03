#!/bin/bash
# Batch 5 on the cair server (14 Nov 2026): same jobs as run_unattended_5.sh, but each queue is started on its
# own, because the GPU here has 12 GB (RTX 5070) instead of 24 GB. Run through on_cair.sh (old paths):
#   bash on_cair.sh bash run_unattended_5_cair.sh asr        # Q0: ASR                      (TASKS="asr")
#   bash on_cair.sh bash run_unattended_5_cair.sh rest       # Q1: PR, SLURP-scenario, SLURP-action
#   bash on_cair.sh bash run_unattended_5_cair.sh sweep      # re-evaluate runs whose test_result.txt has no metric
W=/mnt/storage/puneeth/sal_project_experiments
F=/home/spl-domain/puneeth_fastdata
S=$W/downstream/run_downstream_base.sh
LOG=$F/unattended.log
say() { echo "$(date '+%a %d %H:%M') $*" >> "$LOG"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MODELS="${MODELS:-wav2vec2_large hubert_large}"
case "${1:-}" in
  asr)  say "BATCH 5 (cair) Q0 started: large ASR"
        TASKS="asr" bash $S queue >> $F/downstream_q5_asr.log 2>&1; say "Q0 large ASR queue finished (exit $?)" ;;
  rest) say "BATCH 5 (cair) Q1 started: large ${TASKS:=pr slurp_scenario slurp_action}"
        TASKS="$TASKS" bash $S queue >> $F/downstream_q5_pr_slurp.log 2>&1; say "Q1 large PR+SLURP queue finished (exit $?)" ;;
  sweep)
    for f in $W/downstream/results/*/*_large/layer_*/test_result.txt; do
      grep -q -E "test (per|wer|acc)|test-clean (per|wer|uer)|wer|acc" "$f" && continue
      rel=${f#$W/downstream/results/}; rel=${rel%/test_result.txt}
      IFS=/ read -r task model layer <<< "$rel"
      say "re-evaluating $task $model ${layer#layer_} (no metric in test_result.txt)"
      rm -f "$f"; bash $S one "$task" "$model" "${layer#layer_}" >> "$LOG" 2>&1
    done; say "BATCH 5 (cair) sweep finished" ;;
  *) echo "usage: $0 {asr|rest|sweep}"; exit 1 ;;
esac
