#!/bin/bash
# cair server, 26 Nov 2026. One run at a time (nothing else on the GPU), then noise tests and the summary.
# 1. wav2vec2-large layer 24 with per-utterance mean/variance normalisation per dimension (VARIANT=_cmvn,
#    layer_24_cmvn): layers 23-24 are nearly one constant vector per utterance (frame-frame cosine 0.99, time-varying
#    part 3-6 % of the std; layers 12/20: cosine 0.3-0.4, 72 %), so the raw and the per-frame-LayerNorm (_norm)
#    probes collapse, while CCA (which centres every dimension) still finds phone CCA 0.71. ASR, PR, SLURP-scenario.
# 2. Gap G2 for ASR: wav2vec2-large layers 14, 18, 6, 2 (~4.5 h each).
# Stop any time; a stopped run resumes from its last checkpoint on restart.
#   setsid bash on_cair.sh bash run_cair_extra_asr.sh > /dev/null 2>&1 &
W=/mnt/storage/puneeth/sal_project_experiments; F=/home/spl-domain/puneeth_fastdata; E=/home/spl-domain/anaconda3/envs
R=$W/downstream/results
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
metric() { grep -a -o -i -E "(wer|per|acc): *[0-9.]+" $1 2>/dev/null | tail -1 | grep -o "[0-9.]*$"; }
run() {   # variant task layer
  local rel=$2/wav2vec2_large/layer_$3$1
  [[ -n $(metric $R/$rel/test_result.txt) ]] && return
  say "start $rel (alone)"
  VARIANT=$1 bash downstream/run_downstream_base.sh one $2 wav2vec2_large $3 >> $F/downstream_extra_asr.log 2>&1
  local m=$(metric $R/$rel/test_result.txt)
  [[ -n $m ]] && say "done $rel: $m (OOM skips $(grep -a -c 'CUDA out of memory' $F/downstream_runs/$rel/train.log))" || say "FAILED $rel: no metric"
}
cd $W
while pgrep -f "run_downstream.py -m" > /dev/null; do sleep 300; done
run _cmvn asr 24
run _cmvn pr 24
run _cmvn slurp_scenario 24
for l in 14 18 6 2; do run "" asr $l; done
TASKS="asr pr slurp_scenario" MODELS=wav2vec2_large bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1
$E/puneeth-experiments/bin/python downstream/summarize.py > downstream/summary/summarize_output.txt 2>&1
$E/s3prl-downstream/bin/python downstream/layer_weights.py > downstream/summary/layer_weights_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/plot_summary.py >> downstream/summary/summarize_output.txt 2>&1
say "CMVN + EXTRA ASR LAYERS FINISHED; summary regenerated"
