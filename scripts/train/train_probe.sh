#!/usr/bin/env bash
# Train + test one frozen-layer probe (SUPERB-style, s3prl), exactly as in the experiments.
#   bash scripts/train/train_probe.sh TASK MODEL LAYER [VARIANT]
#   TASK  pr | asr | slurp_scenario | slurp_action
#   MODEL wav2vec2_base | hubert_base | wav2vec2_large | hubert_large
#   LAYER 0..12 (base) / 0..24 (large) | all
#   VARIANT (optional) _rep  clean probe, PR batch 4x8 (noise experiment baseline)
#                      _mc   probe trained on clean/20/10/5/0 dB AWGN
#                      _ftmc layers below LAYER fine-tuned + probe, trained on clean/20/10/5/0 dB AWGN
#                      _ftc  the same fine-tuning on clean audio only (control)
# Checkpoints: $SAL_FAST/downstream_runs/TASK/MODEL/layer_LAYER[VARIANT]/; metrics: downstream/results/...
# Run once first: bash scripts/train/train_probe.sh prepare   (ASR length buckets)
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ ${1:-} == prepare ]]; then exec bash scripts/with_paths.sh bash downstream/run_downstream_base.sh prepare; fi
[[ $# -ge 3 ]] || { sed -n 2,13p "$0"; exit 1; }
VARIANT=${4:-} exec bash scripts/with_paths.sh env VARIANT="${4:-}" bash downstream/run_downstream_base.sh one "$1" "$2" "$3"
