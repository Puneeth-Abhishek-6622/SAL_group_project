#!/bin/bash
# cair server, 28 Nov 2026. Noise experiment for the base models (docs/13_noise_finetuning.md): does training under
# noise, and fine-tuning the layers below the probed one, recover noisy performance and change which layer is best?
# Task PR (phone error rate on LibriSpeech test-clean; clean + 20/10/5/0 dB AWGN at test), wav2vec2-base and
# HuBERT-base, layers 4 6 8 10 12, three conditions (run_downstream_base.sh VARIANT):
#   _rep   frozen upstream, probe trained on clean audio        (baseline; checkpoints are needed here for the noise test)
#   _mc    frozen upstream, probe trained on clean/20/10/5/0 dB (noise-aware probe)
#   _ftmc  layers below the probe fine-tuned (lr 5e-5, CNN frozen) + probe, trained on clean/20/10/5/0 dB
# All at PR batch 4 x 8 accumulation (fine-tuning at 16 does not fit in 12 GB). Phase 1: _rep and _mc in two lanes
# (frozen, ~2-3 GB each). Phase 2: _ftmc alone (~8 GB, 1-2.2 h each), deepest layers first, models alternating.
# Noise tests after each run. No new training run starts after the deadline (DEADLINE, default Tue 1 Dec 20:00).
#   setsid bash on_cair.sh bash run_cair_noise_ft.sh > /dev/null 2>&1 &
W=/mnt/storage/puneeth/sal_project_experiments; F=/home/spl-domain/puneeth_fastdata; E=/home/spl-domain/anaconda3/envs
R=$W/downstream/results; DL=$(date -d "${DEADLINE:-2026-12-01 20:00}" +%s)
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
metric() { grep -a -o -i -E "per: *[0-9.]+" $1 2>/dev/null | tail -1 | grep -o "[0-9.]*$"; }
noise() { TASKS=pr MODELS="wav2vec2_base hubert_base" bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1; }
run() {   # variant model layer
  local rel=pr/$2/layer_$3$1
  [[ -n $(metric $R/$rel/test_result.txt) ]] && return
  (( $(date +%s) > DL )) && { say "noise-ft: deadline passed, $rel not started"; return; }
  say "noise-ft start $rel"
  VARIANT=$1 bash downstream/run_downstream_base.sh one pr $2 $3 >> $F/downstream_noise_ft.log 2>&1
  local m=$(metric $R/$rel/test_result.txt)
  [[ -n $m ]] && say "noise-ft done $rel: PER $m (OOM skips $(grep -a -c 'CUDA out of memory' $F/downstream_runs/$rel/train.log))" \
              || say "noise-ft FAILED $rel: no metric"
}
lane() { local v=$1; for l in 12 8 4 10 6; do for m in wav2vec2_base hubert_base; do run $v $m $l; done; done; }
cd $W
while pgrep -f "run_downstream.py -m" > /dev/null; do sleep 120; done
say "NOISE-FT experiment started (docs/13): phase 1 _rep + _mc in two lanes"
lane _rep & sleep 90; lane _mc & wait
noise
say "noise-ft phase 1 done; phase 2 _ftmc alone"
for l in 12 8 4 10 6; do for m in wav2vec2_base hubert_base; do run _ftmc $m $l; noise; done; done
noise
$E/puneeth-experiments/bin/python downstream/noise_ft_analysis.py > downstream/summary/noise_ft/analysis_output.txt 2>&1
say "NOISE-FT FINISHED; analysis in downstream/summary/noise_ft/"
