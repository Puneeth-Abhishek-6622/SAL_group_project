#!/bin/bash
# cair server, 30 Nov 2026. Reruns found by the result audit (downstream/audit_runs.sh, audit_noise.sh):
#   slurp_action/hubert_large/layer_0     stopped by the slot-2 OOM watchdog at step ~2000 on 22 Nov and then tested
#                                         from states-1750.ckpt (result 0.292 counted as a finished 15k run)
#   slurp_scenario/wav2vec2_base/layer_0  2516 OOM-skipped batches (~14 % of all batches, the longest ones)
#   asr/hubert_base/layer_0               2911 OOM-skipped batches (~16 %)
# Each rerun runs alone on the GPU (no other job), same settings as the original (run_downstream_base.sh one).
# Old run dirs / results / noise results are moved, not deleted, to *_superseded_1130 locations.
# Then: noise tests of the reruns, all summaries and analyses. No new run starts after DEADLINE (Tue 1 Dec 14:00).
#   setsid bash on_cair.sh bash run_cair_fix_1130.sh > /dev/null 2>&1 &
W=/mnt/storage/puneeth/sal_project_experiments; F=/home/spl-domain/puneeth_fastdata; E=/home/spl-domain/anaconda3/envs
DL=$(date -d "${DEADLINE:-2026-12-01 14:00}" +%s)
say() { echo "$(date '+%a %d %H:%M') $*" >> $F/unattended.log; }
cd $W
# wait for the noise fine-tuning experiment (its driver is PID 587946) and anything else on the GPU
while kill -0 587946 2>/dev/null || pgrep -f "[r]un_downstream.py -m" > /dev/null; do sleep 120; done
say "FIX-1130 reruns started (audit 30 Nov): 3 runs alone, then noise tests and summaries"
for r in slurp_action/hubert_large/layer_0 slurp_scenario/wav2vec2_base/layer_0 asr/hubert_base/layer_0; do
  (( $(date +%s) > DL )) && { say "fix-1130: deadline passed, $r not rerun (old result kept)"; continue; }
  t=${r%%/*}; m=$(cut -d/ -f2 <<< $r); l=${r##*_}
  for base in $W/downstream/results $W/downstream/results_noise; do
    [[ -d $base/$r ]] && { mkdir -p ${base}_superseded_1130/$t/$m; mv $base/$r ${base}_superseded_1130/$t/$m/; }
  done
  [[ -d $F/downstream_runs/$r ]] && { mkdir -p $F/downstream_runs_superseded_1130/$t/$m; mv $F/downstream_runs/$r $F/downstream_runs_superseded_1130/$t/$m/; }
  say "fix-1130 start $r"
  bash downstream/run_downstream_base.sh one $t $m $l >> $F/downstream_fix_1130.log 2>&1
  res=$(head -n 1 $W/downstream/results/$r/test_result.txt 2>/dev/null)
  say "fix-1130 done $r: ${res:-NO METRIC} (OOM skips $(grep -a -c 'CUDA out of memory' $F/downstream_runs/$r/train.log 2>/dev/null))"
  TASKS=$t MODELS=$m bash downstream/run_noise_eval.sh >> $F/downstream_noise_eval.log 2>&1
done
$E/puneeth-experiments/bin/python downstream/summarize.py > downstream/summary/summarize_output.txt 2>&1
$E/s3prl-downstream/bin/python downstream/layer_weights.py > downstream/summary/layer_weights_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/plot_summary.py >> downstream/summary/summarize_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/noise_analysis.py > downstream/summary/noise/analysis_output.txt 2>&1
$E/puneeth-experiments/bin/python downstream/noise_ft_analysis.py > downstream/summary/noise_ft/analysis_output.txt 2>&1
say "FIX-1130 FINISHED; all summaries regenerated"
