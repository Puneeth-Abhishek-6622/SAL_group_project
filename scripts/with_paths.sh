#!/usr/bin/env bash
# Run a command with this project's original absolute paths mapped onto your own folders, without root.
# The experiment scripts were run with fixed paths (they are kept exactly as run, so results can be traced to them):
#   /mnt/storage/puneeth/sal_project_experiments   = this repository
#   /mnt/storage/puneeth/sal_final_dataset         = $SAL_DATASET  (mfa_output/, simulation_runs/, LibriSpeech/)
#   /home/spl-domain/puneeth_fastdata              = $SAL_FAST     (LibriSpeech/, SLURP/, models/, run outputs)
#   /home/spl-domain/anaconda3                     = $SAL_CONDA    (conda with envs puneeth-experiments,
#                                                                   s3prl-downstream, layerwise-ref)
# Needs bubblewrap (`bwrap`; apt install bubblewrap). Alternative with root: create those four paths as symlinks.
#   Usage: SAL_DATASET=... SAL_FAST=... SAL_CONDA=... bash scripts/with_paths.sh <command ...>
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${SAL_DATASET:?set SAL_DATASET}" "${SAL_FAST:?set SAL_FAST}" "${SAL_CONDA:?set SAL_CONDA}"
mkdir -p "$SAL_FAST"
exec bwrap --dev-bind / / \
  --tmpfs /mnt --bind "$REPO" /mnt/storage/puneeth/sal_project_experiments \
               --bind "$SAL_DATASET" /mnt/storage/puneeth/sal_final_dataset \
  --tmpfs /home --bind "$HOME" "$HOME" \
               --bind "$SAL_FAST" /home/spl-domain/puneeth_fastdata \
               --bind "$SAL_CONDA" /home/spl-domain/anaconda3 \
  --chdir /mnt/storage/puneeth/sal_project_experiments \
  -- "$@"
