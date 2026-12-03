#!/bin/bash
# cair server (14 Nov 2026): what follows the jobs started by hand, unattended. Run through on_cair.sh:
#   bash on_cair.sh bash run_cair_chains.sh A    # GPU training, one run at a time (see below)
#   bash on_cair.sh bash run_cair_chains.sh B    # after the running large noise CCA: one retry pass + a count
# One training run at a time: measured on 14 Nov, a second GPU training job halves the speed of the ASR run (the
# RTX 5070 is compute-bound), and two runs do not fit in 12 GB without out-of-memory batch skips. Order (plan of
# docs/10 §11, SLURP-action last as the lowest priority):
#   (running ASR queue) -> ASR retry pass -> large PR -> large SLURP-scenario -> batch 6 (layer-10 fix + G3)
#   -> downstream under noise for ASR, PR, SLURP-scenario (downstream/run_noise_eval.sh)
#   -> large SLURP-action -> metric sweep -> downstream under noise for the rest
W=/mnt/storage/puneeth/sal_project_experiments
F=/home/spl-domain/puneeth_fastdata
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
cd $W
case "${1:-}" in
  A) while pgrep -f "run_unattended_5_cair.sh asr" > /dev/null; do sleep 120; done
     bash run_unattended_5_cair.sh asr
     TASKS="pr slurp_scenario" bash run_unattended_5_cair.sh rest; TASKS="pr slurp_scenario" bash run_unattended_5_cair.sh rest
     bash run_unattended_6_cair.sh
     say "noise evaluation (ASR, PR, SLURP-scenario) started"
     TASKS="asr pr slurp_scenario" bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1
     TASKS="slurp_action" bash run_unattended_5_cair.sh rest; TASKS="slurp_action" bash run_unattended_5_cair.sh rest
     bash run_unattended_5_cair.sh sweep
     bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1     # the rest (SLURP-action) + anything missed
     say "noise evaluation finished: $(ls downstream/results_noise/*/*/layer_*/awgn*.txt 2>/dev/null | wc -l) result files"
     say "CHAIN A FINISHED; OOM-skipped batches (task/model/layer=count, non-zero only): $(for d in $F/downstream_runs/*/*_large/layer_*; do n=$(grep -a -c 'CUDA out of memory' $d/train.log 2>/dev/null); [[ ${n:-0} -gt 0 ]] && echo -n "${d#$F/downstream_runs/}=$n "; done)" ;;
  B) while pgrep -f "run_noise_large_lowdisk.sh" > /dev/null; do sleep 120; done
     bash layerwise_cca/scripts/run_noise_large_lowdisk.sh >> layerwise_cca/logs/noise_run_large.log 2>&1
     say "large noise CCA done: $(ls layerwise_cca/results/{phone,word,mel}/*_large__awgn*[0-9].csv 2>/dev/null | wc -l) of 24 result files" ;;
  *) echo "usage: $0 {A|B}"; exit 1 ;;
esac
