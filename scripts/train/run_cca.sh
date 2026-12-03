#!/usr/bin/env bash
# Layer-wise CCA (the analysis itself; no training of a network: CCA projections are fitted per layer).
#   bash scripts/train/run_cca.sh base     wav2vec2/HuBERT base + random-init: extract layers, then CCA phone/word/intra/mel
#   bash scripts/train/run_cca.sh large    wav2vec2/HuBERT large
#   bash scripts/train/run_cca.sh noise    the same CCA on AWGN dev-clean (20/10/5/0 dB); clean targets
#   bash scripts/train/run_cca.sh reference  the authors' released code (prep, extract, cca) for comparison
# Add --skip-extract after base/large to reuse extracted features. Results: layerwise_cca/results/{phone,word,mel,intra}/
set -euo pipefail
cd "$(dirname "$0")/../.."
w=(bash scripts/with_paths.sh)
case ${1:-} in
  base)  "${w[@]}" bash layerwise_cca/scripts/run_all_base.sh "${@:2}" ;;
  large) "${w[@]}" bash layerwise_cca/scripts/run_all_large.sh "${@:2}" ;;
  noise) "${w[@]}" bash layerwise_cca/scripts/run_noise.sh ;;
  reference) for s in prep extract cca; do "${w[@]}" bash reference/run_reference_base.sh $s; done ;;
  *) sed -n 2,8p "$0"; exit 1 ;;
esac
