#!/usr/bin/env bash
# Rebuild the third-party code at the exact commits used, with our changes applied.
#   downstream/s3prl                  s3prl v0.4.17 (a03430cc) + patches/s3prl_v0.4.17_a03430cc.diff + patches/s3prl_new_files/
#   src/fairseq                       fairseq 3d262bb (pip install -e; used by our CCA code and s3prl)
#   reference/layerwise-analysis      the authors' code (c030f2a), used to check our numbers
#   reference/pckg/fairseq            fairseq 0b54d9f, the version the authors' code pins
# Usage: bash scripts/setup_third_party.sh      (needs git and internet; a folder that already exists is skipped)
set -euo pipefail
cd "$(dirname "$0")/.."
P=$PWD/patches
fetch() {  # url dir commit patch: fetch only that commit (shallow), check it out, apply our patch
  if [[ -d $2/.git ]]; then echo "$2 exists, left as is"; return; fi
  git init -q "$2"; git -C "$2" remote add origin "$1"
  git -C "$2" fetch -q --depth 1 origin "$3"; git -C "$2" checkout -q FETCH_HEAD
  git -C "$2" apply "$4"
  echo "$2 at ${3:0:8} + $(basename "$4")"
}
fetch https://github.com/s3prl/s3prl.git downstream/s3prl a03430cc8a78585770eab67f4d90d2af421e446b "$P/s3prl_v0.4.17_a03430cc.diff"
cp -r "$P"/s3prl_new_files/* downstream/s3prl/s3prl/
fetch https://github.com/facebookresearch/fairseq.git src/fairseq 3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99 "$P/fairseq_3d262bb_py311.diff"
fetch https://github.com/ankitapasad/layerwise-analysis.git reference/layerwise-analysis c030f2aa0213e7021d6de80a70a29c50761f220c "$P/layerwise-analysis_c030f2a.diff"
fetch https://github.com/facebookresearch/fairseq.git reference/pckg/fairseq 0b54d9fb2e42c2f40db3449ca34586952b8abe94 "$P/reference_fairseq_0b54d9f.diff"
# Results of the authors' code on our server (read by paper/compare_paper.py from reference/layerwise-analysis/logs)
mkdir -p reference/layerwise-analysis/logs && cp -r --update=none reference/authors_code_results/* reference/layerwise-analysis/logs/
echo "third-party code ready. Next: pip install -e src/fairseq && pip install -e downstream/s3prl"
