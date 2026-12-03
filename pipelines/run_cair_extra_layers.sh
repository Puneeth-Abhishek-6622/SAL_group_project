#!/bin/bash
# cair server, 23 Nov 2026. Gap G2 (docs/12): the paper probes every other layer of the large models; we ran 9-10.
# Uses the GPU time left after the normalised reruns: wav2vec2-large layers 2 6 14 18 on PR, SLURP-scenario and
# SLURP-action (12 runs). wav2vec2-large is padding-invariant, so these use the small batch (run_downstream_base.sh)
# and two lanes share the GPU (per-run locks). Not included: ASR (~4.5 h per layer, alone on the GPU) and
# HuBERT-large (full batch only: its features depend on padding). Then their noise evaluation, then the summary
# tables and figures are regenerated. Stop any time: finished runs are kept, a stopped run resumes on restart.
#   setsid bash on_cair.sh bash run_cair_extra_layers.sh > /dev/null 2>&1 &
W=/mnt/storage/puneeth/sal_project_experiments; F=/home/spl-domain/puneeth_fastdata; E=/home/spl-domain/anaconda3/envs
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
cd $W
until grep -q "NORM RERUNS FINISHED" $F/unattended.log; do sleep 600; done
sleep 900   # let run_cair_final_summary.sh finish first
say "EXTRA LAYERS (gap G2) started: wav2vec2_large layers 2 6 14 18 x pr slurp_scenario slurp_action, two lanes"
q() { MODELS=wav2vec2_large TASKS="pr slurp_scenario slurp_action" LAYERS="2 6 14 18" bash downstream/run_downstream_base.sh queue >> $F/downstream_extra_layers_$1.log 2>&1; }
for pass in 1 2; do q L1 & sleep 120; q L2 & wait; done
say "extra layers done: $(ls $W/downstream/results/{pr,slurp_scenario,slurp_action}/wav2vec2_large/layer_{2,6,14,18}/test_result.txt 2>/dev/null | wc -l) of 12; OOM skips $(cat $F/downstream_runs/{pr,slurp_*}/wav2vec2_large/layer_{2,6,14,18}/train.log 2>/dev/null | grep -a -c 'CUDA out of memory')"
TASKS="pr slurp_scenario slurp_action" MODELS=wav2vec2_large bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1
$E/puneeth-experiments/bin/python downstream/summarize.py > downstream/summary/summarize_output.txt 2>&1
$E/s3prl-downstream/bin/python downstream/layer_weights.py > downstream/summary/layer_weights_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/plot_summary.py >> downstream/summary/summarize_output.txt 2>&1
say "EXTRA LAYERS FINISHED; summary tables and figures regenerated"
