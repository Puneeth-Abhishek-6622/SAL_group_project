#!/bin/bash
# 19 Nov: slot 2 stopped a 3rd time (Thu 19 11:40): HuBERT-large SLURP at batch 32 skips ~30 batches on OOM even
# alone, so the watchdog fires at once beside any HuBERT-large run. Restart it only when chain A trains
# wav2vec2-large SLURP-action (small batch, ~2-5 GB): both queues then share those 10 runs.
until pgrep -f "downstream_runs/slurp_action/wav2vec2_large" > /dev/null; do sleep 300; done
sleep 600
cd /mnt/storage/puneeth/sal_project_experiments && exec bash run_cair_slot2.sh
