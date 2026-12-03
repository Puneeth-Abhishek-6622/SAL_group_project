#!/usr/bin/env bash
# Large-model noise CCA with little free disk (RESUME_ON_NEW_SERVER.md §4 step 2, cair server): one model and
# noise level at a time; its features (≈ 31 GB) are deleted as soon as its three result CSVs exist.
#   bash ../on_cair.sh bash scripts/run_noise_large_lowdisk.sh
cd "$(dirname "$0")/.."
# The env's editable fairseq 0.12.2 (sal_project_experiments/src/fairseq) was not copied to this server; use the
# fairseq checkout of the reference run (commit 0b54d9f, same py3.11 patches; docs/07). Checked on 14 Nov against
# the partial wav2vec2_large__awgn10 CCA logs from the old server.
[[ -d /mnt/storage/puneeth/sal_project_experiments/src/fairseq ]] || \
  export PYTHONPATH=/mnt/storage/puneeth/sal_project_experiments/reference/pckg/fairseq${PYTHONPATH:+:$PYTHONPATH}
FEAT=/home/spl-domain/puneeth_fastdata/layerwise_cca_features
for c in ${CONDS:-awgn10 awgn20 awgn5 awgn0}; do for v in ${VARIANTS:-wav2vec2_large hubert_large}; do n=${v}__$c
  ls results/{phone,word,mel}/$n.csv >/dev/null 2>&1 || VARIANTS=$v CONDS=$c bash scripts/run_noise.sh
  ls results/{phone,word,mel}/$n.csv >/dev/null 2>&1 && rm -rf "$FEAT/$n"
done; done
echo "$(date '+%d %H:%M') LARGE NOISE CCA (low disk) FINISHED"
