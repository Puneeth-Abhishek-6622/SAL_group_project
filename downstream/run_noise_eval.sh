#!/usr/bin/env bash
# Downstream under noise (docs/10 §11): the clean-trained probes are tested on AWGN versions of their test set
# (LibriSpeech test-clean for PR/ASR, SLURP test), without retraining. The noise is added inside s3prl's test loop
# (S3PRL_EVAL_AWGN_SNR, downstream/s3prl/s3prl/downstream/runner.py): y = x + n, SNR over the whole utterance, the
# definition of the noisy dev-clean used for the CCA (docs/11). Same checkpoint and test batch size as the clean test.
#   bash run_noise_eval.sh                                             # every finished run whose checkpoint is here
#   TASKS="pr asr" MODELS="wav2vec2_large" SNRS="10 0" bash run_noise_eval.sh
# Result: downstream/results_noise/<task>/<model>/layer_<n>/awgn<snr>.txt (metric line); finished ones are skipped.
set -uo pipefail
W=/mnt/storage/puneeth/sal_project_experiments
FAST=/home/spl-domain/puneeth_fastdata
PY=/home/spl-domain/anaconda3/envs/s3prl-downstream/bin/python
export PYTHONPATH=$W/downstream/s3prl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${OUT:=$W/downstream/results_noise}" "${TMP:=$FAST/downstream_runs_noise}"
RUNS=$FAST/downstream_runs
cd $W/downstream/s3prl/s3prl
for task in ${TASKS:-asr pr slurp_scenario slurp_action}; do
  TEST=test; [[ $task == asr ]] && TEST=test-clean
  for model in ${MODELS:-wav2vec2_large hubert_large wav2vec2_base hubert_base}; do
    for d in $(ls -dv $RUNS/$task/$model/layer_* 2>/dev/null); do
      rel=$task/$model/${d##*/}
      grep -q -i -E "per|wer|acc" $W/downstream/results/$rel/test_result.txt 2>/dev/null || continue   # clean run finished?
      ck=$d/$(sed -n 's/^evaluated checkpoint: //p' $d/eval_ckpt.txt 2>/dev/null); [[ -f $ck ]] || continue  # checkpoint here?
      for snr in ${SNRS:-20 10 5 0}; do
        res=$OUT/$rel/awgn$snr.txt
        grep -q -i -E "per|wer|acc" $res 2>/dev/null && continue
        x=$TMP/$rel/awgn$snr; mkdir -p $x $OUT/$rel
        eo=${EVAL_O:-}; [[ $model == hubert_large && $task == slurp_* ]] && eo=config.downstream_expert.datarc.eval_batch_size=8${eo:+,,$eo}   # as its clean test (19 Nov)
        # layer_<n>_norm runs (VARIANT=_norm, run_downstream_base.sh) need their single-layer LayerNorm at test time too
        S3PRL_SELECTED_LAYER_NORM=$([[ $d == *_norm ]] && echo 1 || echo 0) S3PRL_SELECTED_LAYER_CMVN=$([[ $d == *_cmvn ]] && echo 1 || echo 0) S3PRL_TRUNCATE_TRAINABLE=$([[ $d == *_ftmc || $d == *_ftmc_s2 || $d == *_ftc ]] && echo 1 || echo 0) S3PRL_EVAL_AWGN_SEED=1337 S3PRL_EVAL_AWGN_SNR=$snr $PY run_downstream.py -m evaluate -t $TEST -e $ck \
            -o "args.expdir=$x${eo:+,,$eo}" > $x/test.log 2>&1
        grep -a -i -E "^$TEST |test.*(per|wer|acc)" $x/test.log | tail -n 3 > $res || true
        echo "$(date '+%d %H:%M') $rel awgn$snr: $(head -n 1 $res) (clean: $(head -n 1 $W/downstream/results/$rel/test_result.txt))"
      done
    done
  done
done
echo "$(date '+%d %H:%M') NOISE EVAL FINISHED"
