#!/bin/bash
# cair server, 15 Nov 2026: second GPU queue beside chain A (user request: use the free GPU memory).
# wav2vec2-large PR -> SLURP-scenario -> SLURP-action at the small-batch setting (run_downstream_base.sh; equivalent
# results because wav2vec2-large is padding-invariant). Per-run locks keep it off the runs chain A is doing.
#   setsid bash on_cair.sh bash run_cair_slot2.sh      (setsid: the watchdog stops the whole session)
# Watchdog: s3prl silently skips a batch on CUDA out-of-memory. If any new "CUDA out of memory" line appears in any
# training log under downstream_runs while slot 2 runs, slot 2 is stopped at once (its run resumes later from its last
# checkpoint, in chain A), so sharing the GPU never costs the main queue batches. Peak memory per process is logged.
W=/mnt/storage/puneeth/sal_project_experiments
F=/home/spl-domain/puneeth_fastdata
LOG=$F/unattended.log; WD=$F/slot2_watchdog.log
say() { echo "$(date '+%a %d %H:%M') $*" >> $LOG; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MODELS=wav2vec2_large
oom_total() { cat $F/downstream_runs/*/*/layer_*/train.log 2>/dev/null | grep -a -c "CUDA out of memory"; }
watchdog() {
  local base=$(oom_total) sid=$(ps -o sid= -p $$ | tr -d ' ')
  declare -A peak
  while sleep 30; do
    while read -r pid mem; do [[ -n "$pid" ]] && (( mem > ${peak[$pid]:-0} )) && { peak[$pid]=$mem; echo "$(date '+%d %H:%M:%S') peak pid $pid $mem MiB ($(ps -o args= -p $pid | grep -o 'downstream_runs[^ ]*\|-e [^ ]*\|-p [^ ]*' | head -1))" >> $WD; }; done \
      < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d ',')
    local now=$(oom_total)
    if (( now > base )); then
      say "SLOT 2 STOPPED by its watchdog: $((now - base)) new CUDA out-of-memory batch skip(s): $(grep -a -l 'CUDA out of memory' $(ls -t $F/downstream_runs/*/*/layer_*/train.log | head -4) | sed "s#$F/downstream_runs/##" | tr '\n' ' ')"
      pkill -s $sid -f run_downstream; sleep 5; pkill -9 -s $sid -f run_downstream; pkill -s $sid; exit 0
    fi
  done
}
watchdog &
say "SLOT 2 started: wav2vec2_large pr slurp_scenario slurp_action (small batch), with OOM watchdog"
for pass in 1 2; do
  TASKS="pr slurp_scenario slurp_action" bash $W/downstream/run_downstream_base.sh queue >> $F/downstream_slot2.log 2>&1
done
say "SLOT 2 FINISHED"
kill %1 2>/dev/null
