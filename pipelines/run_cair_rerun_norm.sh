#!/bin/bash
# cair server. Normalised-feature reruns (VARIANT=_norm in downstream/run_downstream_base.sh, dirs layer_<n>_norm;
# the failed raw runs stay). History:
#  16 Nov: wav2vec2-large layer 24 (after the final LayerNorm) has feature std 0.26 against 5-28 for layers 0-21,
#          and layers 22-23 have std 1200-2200, which swamp the unnormalised weighted sum ("all"). Layer 24 phone
#          CCA is 0.71 (layer 0: 0.54, which reached 33.6 % WER), so the information is there.
#  23 Nov: the first attempt did nothing: `run_downstream_base.sh one` died under set -e on a fresh run dir (fixed
#          25 Nov) and this script logged the empty results as done. Two parallel lanes on the G2 extra layers
#          gave 4106 OOM-skipped batches in slurp_action layer 6 (moved to downstream_runs_aborted, redone here).
#  25 Nov: one run at a time (layer 24 / all keep the whole 24-layer encoder: the largest memory), ordered by
#          importance; a rerun that ends without a metric is logged as FAILED, then the next one runs.
#   setsid bash on_cair.sh bash run_cair_rerun_norm.sh > /dev/null 2>&1 &
W=/mnt/storage/puneeth/sal_project_experiments
F=/home/spl-domain/puneeth_fastdata
R=$W/downstream/results
E=/home/spl-domain/anaconda3/envs
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
metric() { grep -a -o -i -E "(wer|per|acc): *[0-9.]+" $1 2>/dev/null | tail -1 | grep -o "[0-9.]*$"; }
run() {   # variant task layer
  local v=$1 t=$2 l=$3 rel=$2/wav2vec2_large/layer_$3$1
  metric $R/$rel/test_result.txt > /dev/null && [[ -n $(metric $R/$rel/test_result.txt) ]] && return
  say "start $rel (one run at a time)"
  VARIANT=$v bash downstream/run_downstream_base.sh one $t wav2vec2_large $l >> $F/downstream_rerun_norm.log 2>&1
  local m=$(metric $R/$rel/test_result.txt)
  if [[ -n $m ]]; then say "done $rel: $m (OOM skips $(grep -a -c 'CUDA out of memory' $F/downstream_runs/$rel/train.log))"
  else say "FAILED $rel: no metric; see $F/downstream_rerun_norm.log and $F/downstream_runs/$rel/"; fi
}
cd $W
while pgrep -f "run_downstream.py -m" > /dev/null; do sleep 300; done   # nothing else on the GPU
run "" slurp_action 6          # G2 layer redone alone (two-lane run skipped 4106 batches)
run _norm asr 24
run _norm asr all
run _norm pr 24
run _norm slurp_scenario 24
run _norm slurp_scenario all
run _norm slurp_action 24
run _norm slurp_action all
TASKS="asr pr slurp_scenario slurp_action" MODELS=wav2vec2_large bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1
$E/puneeth-experiments/bin/python downstream/summarize.py > downstream/summary/summarize_output.txt 2>&1
$E/s3prl-downstream/bin/python downstream/layer_weights.py > downstream/summary/layer_weights_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/plot_summary.py >> downstream/summary/summarize_output.txt 2>&1
say "NORM RERUNS FINISHED (one at a time); summary tables and figures regenerated"
