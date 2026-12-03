#!/bin/bash
# cair server, 1 Dec 2026. Two additions to the noise experiment (docs/13), base models, PR, batch 4 x 8:
#   _ftc      layers below the probe fine-tuned on CLEAN audio only (control: is the noisy-test gain of _ftmc due to
#             fine-tuning itself or to training under noise?)   layers 12 and 8, both models
#   _ftmc_s2  _ftmc with seed 2 (seed variation of the main result)   layer 12, both models
# Test noise is fixed to seed 1337 for every run (S3PRL_EVAL_AWGN_SEED in run_noise_eval.sh), as in all earlier tests.
# Runs one at a time; noise tests after each; no new run after DEADLINE (Wed 2 Dec 09:00); then the analysis.
#   setsid bash on_cair.sh bash run_cair_ft_control.sh > /dev/null 2>&1 &
W=/mnt/storage/puneeth/sal_project_experiments; F=/home/spl-domain/puneeth_fastdata; E=/home/spl-domain/anaconda3/envs
R=$W/downstream/results; DL=$(date -d "${DEADLINE:-2026-12-02 09:00}" +%s)
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
metric() { grep -a -o -i -E "per: *[0-9.]+" $1 2>/dev/null | tail -1 | grep -o "[0-9.]*$"; }
run() {   # variant model layer
  local rel=pr/$2/layer_$3$1
  [[ -n $(metric $R/$rel/test_result.txt) ]] && return
  (( $(date +%s) > DL )) && { say "ft-control: deadline passed, $rel not started"; return; }
  say "ft-control start $rel"
  VARIANT=$1 bash downstream/run_downstream_base.sh one pr $2 $3 >> $F/downstream_ft_control.log 2>&1
  local m=$(metric $R/$rel/test_result.txt)
  [[ -n $m ]] && say "ft-control done $rel: PER $m (OOM skips $(grep -a -c 'CUDA out of memory' $F/downstream_runs/$rel/train.log))" \
              || say "ft-control FAILED $rel: no metric"
  TASKS=pr MODELS=$2 bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1
}
cd $W
say "FT-CONTROL started (docs/13 §2d): _ftc L12/L8, then _ftmc_s2 L12, both base models"
for l in 12 8; do for m in wav2vec2_base hubert_base; do run _ftc $m $l; done; done
for m in wav2vec2_base hubert_base; do run _ftmc_s2 $m 12; done
$E/puneeth-experiments/bin/python downstream/noise_ft_analysis.py > downstream/summary/noise_ft/analysis_output.txt 2>&1
say "FT-CONTROL FINISHED; analysis in downstream/summary/noise_ft/"
