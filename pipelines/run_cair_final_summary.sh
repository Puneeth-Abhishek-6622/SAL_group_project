#!/bin/bash
# 23 Nov: once the normalised reruns (and with them all GPU work) are finished, regenerate the summary tables and
# figures: downstream/summary/*.csv, downstream/summary/plots/*.png, layerwise_cca/results/plots/noise_cca.png.
W=/mnt/storage/puneeth/sal_project_experiments; F=/home/spl-domain/puneeth_fastdata; E=/home/spl-domain/anaconda3/envs
until grep -q "NORM RERUNS FINISHED" $F/unattended.log; do sleep 600; done
cd $W
$E/puneeth-experiments/bin/python downstream/summarize.py > downstream/summary/summarize_output.txt 2>&1
$E/s3prl-downstream/bin/python downstream/layer_weights.py > downstream/summary/layer_weights_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/plot_summary.py >> downstream/summary/summarize_output.txt 2>&1
echo "$(date '+%a %d %H:%M') FINAL SUMMARY regenerated (downstream/summary/, plots/)" >> $F/unattended.log
