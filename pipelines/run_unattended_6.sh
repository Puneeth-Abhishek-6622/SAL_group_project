#!/bin/bash
# Batch 6 (10 Nov 2026): gap G3 — longer wav2vec2-base SLURP-scenario training (15k -> 50k steps, all 14 layer
# settings), started when the batch-5 large-model ASR queue (Q0) releases its share of the GPU.
F=/home/spl-domain/puneeth_fastdata
LOG=$F/unattended.log
say() { echo "$(date '+%a %d %H:%M') $*" >> "$LOG"; }
say "BATCH 6 waiting for the batch-5 ASR queue"
until grep -q "Q0 large ASR queue finished" "$LOG"; do sleep 300; done
say "BATCH 6 started: G3 wav2vec2_base slurp_scenario 15k -> 50k"
bash /mnt/storage/puneeth/sal_project_experiments/downstream/run_slurp_long.sh slurp_scenario wav2vec2_base > $F/downstream_q6_long.log 2>&1
say "BATCH 6 FINISHED (exit $?)"
