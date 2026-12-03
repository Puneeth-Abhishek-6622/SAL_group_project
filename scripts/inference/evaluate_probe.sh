#!/usr/bin/env bash
# Inference with a trained probe checkpoint on its test set, clean or with white noise at a given SNR.
#   bash scripts/inference/evaluate_probe.sh CKPT [SPLIT] [SNR_DB]
#   CKPT   e.g. checkpoints/pr/hubert_large/layer_24/dev-best.ckpt  (or a .eval.ckpt from the Drive folder);
#          it must be inside this repository or your home directory (the paths scripts/with_paths.sh keeps)
#   SPLIT  test (PR, SLURP; default) | test-clean (ASR)
#   SNR_DB empty = clean; 20 | 10 | 5 | 0 = AWGN added on the fly (seed 1337), as in the noise experiments
# Prints the metric line (test per / test-clean wer / test acc). Log: $SAL_FAST/inference/<name>/test.log
# A checkpoint keeps the settings it was trained with (upstream model file, data paths), so the models
# (scripts/download_models.sh) and the data must be where scripts/with_paths.sh maps them.
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD; CK=$(realpath "$1"); SPLIT=${2:-test}; SNR=${3:-}
[[ $CK == "$REPO"/* ]] && CK=/mnt/storage/puneeth/sal_project_experiments/${CK#"$REPO"/}
name=$(echo "${CK#*checkpoints/}" | tr '/' '_' | sed 's/\.ckpt$//')${SNR:+_awgn$SNR}
flags="S3PRL_EVAL_AWGN_SEED=1337"
[[ -n $SNR ]] && flags+=" S3PRL_EVAL_AWGN_SNR=$SNR"
[[ $CK == *_norm* ]] && flags+=" S3PRL_SELECTED_LAYER_NORM=1"
[[ $CK == *_ftmc* || $CK == *_ftc* ]] && flags+=" S3PRL_TRUNCATE_TRAINABLE=1"
extra=""; [[ $CK == *hubert_large* && $CK == *slurp* ]] && extra=",,config.downstream_expert.datarc.eval_batch_size=8"
OUTD=/home/spl-domain/puneeth_fastdata/inference/$name
exec bash scripts/with_paths.sh bash -c "
  set -o pipefail; mkdir -p $OUTD; cd downstream/s3prl/s3prl
  env $flags PYTHONPATH=/mnt/storage/puneeth/sal_project_experiments/downstream/s3prl \
    /home/spl-domain/anaconda3/envs/s3prl-downstream/bin/python run_downstream.py -m evaluate -t $SPLIT \
    -e $CK -o 'args.expdir=$OUTD$extra' > $OUTD/test.log 2>&1
  grep -a -i -E '^$SPLIT |test.*(per|wer|acc)' $OUTD/test.log | tail -n 3"
