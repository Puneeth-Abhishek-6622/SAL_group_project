#!/usr/bin/env bash
# Test every finished clean-trained probe on AWGN versions of its test set (20/10/5/0 dB), no retraining.
#   bash scripts/inference/evaluate_noise_all.sh
#   TASKS="pr asr" MODELS="wav2vec2_large" SNRS="10 0" bash scripts/inference/evaluate_noise_all.sh
# Results: downstream/results_noise/<task>/<model>/layer_<n>/awgn<snr>.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash scripts/with_paths.sh bash downstream/run_noise_eval.sh
