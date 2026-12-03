#!/usr/bin/env bash
# Evaluation: tables, correlations and figures from the result files already in this repository.
# Works on the shipped results without any GPU, data or checkpoints (except layer_weights.py, which reads the
# layer_all checkpoints from $SAL_FAST/downstream_runs and is skipped if they are absent).
#   bash scripts/evaluation/make_all_tables.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
E=/home/spl-domain/anaconda3/envs; w=(bash scripts/with_paths.sh)
"${w[@]}" $E/puneeth-experiments/bin/python layerwise_cca/scripts/04_plot_results.py   # CCA curves
"${w[@]}" $E/puneeth-experiments/bin/python downstream/summarize.py         # downstream tables + Spearman rho vs CCA
"${w[@]}" $E/puneeth-experiments/bin/python downstream/plot_summary.py      # paper Fig. 6 / 7 and noise figures
"${w[@]}" $E/puneeth-experiments/bin/python downstream/noise_analysis.py    # CCA and task scores vs SNR
"${w[@]}" $E/puneeth-experiments/bin/python downstream/noise_ft_analysis.py # noise-trained / fine-tuned probes
"${w[@]}" $E/s3prl-downstream/bin/python downstream/layer_weights.py        # learned layer weights vs task scores
"${w[@]}" $E/puneeth-experiments/bin/python paper/compare_paper.py          # ours vs paper vs authors' code
"${w[@]}" $E/puneeth-experiments/bin/python paper/plot_paper_vs_ours.py paper/compare_cca_layers.csv paper/paper_vs_ours.png
echo "outputs: layerwise_cca/results/plots, downstream/summary, paper/compare_*.csv"
