#!/usr/bin/env bash
# Pretrained models (public fairseq releases), checked against environment/checkpoint_sha256.txt, then converted
# to s3prl's format with s3prl's own converters (needs scripts/setup_third_party.sh first).
#   Usage: SAL_FAST=/path/to/fastdata bash scripts/download_models.sh       (env: s3prl-downstream)
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SAL_FAST:?set SAL_FAST}"; PY=${PY:-python}
B=layerwise_cca/models/fairseq; L=$SAL_FAST/models; mkdir -p $B $L downstream/ckpts
get() { [[ -f $2 ]] || wget -O "$2" "$1"; }
get https://dl.fbaipublicfiles.com/fairseq/wav2vec/wav2vec_small.pt    $B/wav2vec2_base.pt
get https://dl.fbaipublicfiles.com/hubert/hubert_base_ls960.pt         $B/hubert_base_ls960.pt
get https://dl.fbaipublicfiles.com/fairseq/wav2vec/wav2vec_vox_new.pt  $L/wav2vec2_large_lv60.pt
get https://dl.fbaipublicfiles.com/hubert/hubert_large_ll60k.pt        $L/hubert_large_ll60k.pt
for f in $B/wav2vec2_base.pt $B/hubert_base_ls960.pt $L/wav2vec2_large_lv60.pt $L/hubert_large_ll60k.pt; do
  want=$(grep " $(basename $f)$" environment/checkpoint_sha256.txt | head -1 | cut -d' ' -f1)
  got=$(sha256sum $f | cut -d' ' -f1)
  [[ $want == "$got" ]] && echo "sha256 ok  $f" || { echo "sha256 MISMATCH $f"; exit 1; }
done
export PYTHONPATH=$PWD/downstream/s3prl
conv() {  # the converter writes <output_dir>/<input name>; convert in a temporary dir, then rename
  [[ -f $3 ]] && return; local t; t=$(mktemp -d)
  $PY -m s3prl.upstream.$1.convert "$2" --output_dir "$t" && mv "$t/$(basename $2)" "$3"; rmdir "$t"; }
conv wav2vec2 $B/wav2vec2_base.pt         downstream/ckpts/wav2vec2_base.converted.pt
conv hubert   $B/hubert_base_ls960.pt     downstream/ckpts/hubert_base_ls960.converted.pt
conv wav2vec2 $L/wav2vec2_large_lv60.pt   $L/wav2vec2_large_lv60.converted.pt
conv hubert   $L/hubert_large_ll60k.pt    $L/hubert_large_ll60k.converted.pt
echo "models ready (converted files: compare with environment/checkpoint_sha256.txt)"
