#!/usr/bin/env bash
# Official layerwise-analysis pipeline (commit c030f2a) for the base models, following
# examples/recipe.sh and README.md. Run from anywhere; everything happens inside the repo clone.
#   bash run_reference_base.sh prep      # alignments -> json, sample sets 1..3, one-hot embeddings
#   bash run_reference_base.sh extract   # representations + fbanks (GPU)
#   bash run_reference_base.sh cca       # cca_intra / cca_mel / cca_phone / cca_word (CPU)
# Deviations from recipe.sh (see docs/07_reference_repo_run.md):
#   * only dev-clean audio is needed; train-* TextGrids are read only to build phone.lst / word.lst
#   * models: wav2vec_small, hubert_small, randominit_small (= the paper's 12-layer models + rand-init)
set -euo pipefail
R=/mnt/storage/puneeth/sal_project_experiments/reference
REPO=$R/layerwise-analysis
PY=/home/spl-domain/anaconda3/envs/layerwise-ref/bin/python
export PATH=/home/spl-domain/anaconda3/envs/layerwise-ref/bin:$PATH   # repo scripts call bare `python`
export PYTHONPATH=$R/pckg/fairseq          # fairseq @0b54d9f + modellib_addons + py3.11/torch2.6 fixes
# Blackwell/Ampere+ GPUs run fp32 convolutions in TF32 by default; the repo's transform_rep sanity
# check (|mean diff| < 2e-8) needs true fp32, as on the GPUs the code was written for.
export NVIDIA_TF32_OVERRIDE=0
LS=/mnt/storage/puneeth/sal_final_dataset/LibriSpeech
AL=$R/data/alignments/librispeech_alignments_json
TG=$R/data/alignments                      # unzipped TextGrids: $TG/<split>/<spk>/<chap>/*.TextGrid
SAVE=/home/spl-domain/puneeth_fastdata/reference_save   # $save_dir_pth, on NVMe (was $R/save on NTFS)
CKPT=$R/ckpts
MODELS=${MODELS:-"wav2vec_small hubert_small randominit_small"}   # override, e.g. MODELS=hubert_large
SAMPLES="1 2 3"
cd "$REPO"
mkdir -p "$AL" "$SAVE" logs

case "${1:-}" in
prep)
  # recipe step 1 (prepare_alignment_files.sh steps 2-3), with the TextGrids already unzipped
  for split in dev-clean train-clean-100 train-clean-360 train-other-500; do
    [ -e "$AL/$split" ] || ln -s "$TG/$split" "$AL/$split"
    $PY codes/prepare/read_librispeech_alignments.py read save_data "$AL" "$split" "$LS/$split" flac
  done
  # recipe step 2: sample sets (frame: 500 utts; phone: 39 types; word: 500 types)
  for s in $SAMPLES; do
    for span in frame phone word; do
      bash scripts/create_librispeech_data_samples.sh "$s" "$LS" "$AL" dev-clean "$span"
    done
  done
  # recipe step 3: one-hot embedding maps for cca_phone / cca_word
  bash scripts/save_embeddings.sh "$SAVE" "$AL" one-hot
  ;;
extract)
  # skip a step whose output directory already holds the expected layer files (resume after interruption)
  done_dir() { [[ $(ls "$1"/layer_*.npy 2>/dev/null | wc -l) -ge $2 ]]; }
  for m in $MODELS; do
    for s in $SAMPLES; do
      base=$SAVE/$m/librispeech_dev-clean_sample$s
      done_dir "$base/local/frame_level" 7 && [[ -f $SAVE/fbanks/librispeech_dev-clean_sample$s/all_features_downsampled.npy ]] \
        || bash scripts/extract_rep.sh "$m" "$CKPT" "$s" local frame 0 dev-clean "$SAVE" "$R/pckg" librispeech
      done_dir "$base/contextualized/frame_level" 13 \
        || bash scripts/extract_rep.sh "$m" "$CKPT" "$s" contextualized frame 0 dev-clean "$SAVE" "$R/pckg" librispeech
      for span in phone word; do
        n=$(ls data_samples/librispeech/${span}_level/dev-clean_segments_sample${s}_*.json | wc -l)
        for sub in $(seq 0 $((n - 1))); do
          done_dir "$base/contextualized/${span}_level/$sub" 13 \
            || bash scripts/extract_rep.sh "$m" "$CKPT" "$s" contextualized "$span" "$sub" dev-clean "$SAVE" "$R/pckg" librispeech
        done
      done
    done
  done
  ;;
cca)
  # skip experiments whose score file already exists (resume after interruption)
  for m in $MODELS; do
    for s in $SAMPLES; do
      d=logs/librispeech_$m
      [[ -f $d/cca_phone_dev-clean_sample$s.json ]] || bash scripts/get_cca_scores.sh "$m" "$s" cca_phone phone "$SAVE"
      [[ -f $d/cca_word_dev-clean_sample$s.json ]]  || bash scripts/get_cca_scores.sh "$m" "$s" cca_word word "$SAVE"
      [[ -f $d/cca_mel_dev-clean_sample$s.json ]]   || bash scripts/get_cca_scores.sh "$m" "$s" cca_mel frame "$SAVE"
      [[ -f $d/cca-wrt-layer0_dev-clean_sample$s.json ]] || bash scripts/get_cca_scores.sh "$m" "$s" cca_intra frame "$SAVE"
    done
  done
  ;;
*) echo "usage: $0 {prep|extract|cca}"; exit 1 ;;
esac
