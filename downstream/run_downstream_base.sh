#!/usr/bin/env bash
# Reduced-step SUPERB downstream evaluation of frozen wav2vec2-base / HuBERT-base layers (paper Sec. 4-5.3).
#   bash run_downstream_base.sh prepare                      # LibriSpeech root + ASR length buckets
#   bash run_downstream_base.sh one TASK MODEL LAYER         # train + test one run (LAYER = 0..12 or "all")
#   bash run_downstream_base.sh queue                        # every TASK x MODEL x LAYER, skipping finished runs
#   WORKER=0 NWORKERS=2 bash run_downstream_base.sh queue    # this worker takes every NWORKERS-th job
# TASK: pr | asr | slurp_scenario | slurp_action      MODEL: wav2vec2_base | hubert_base | wav2vec2_large | hubert_large
# Steps are reduced from SUPERB (PR 100k, ASR 200k, IC 200k); see docs/08_downstream.md.
set -euo pipefail
W=/mnt/storage/puneeth/sal_project_experiments
S3=$W/downstream/s3prl/s3prl
PY=/home/spl-domain/anaconda3/envs/s3prl-downstream/bin/python
export PYTHONPATH=$W/downstream/s3prl
FAST=/home/spl-domain/puneeth_fastdata   # native ext4 NVMe; /mnt/storage is NTFS via single-threaded ntfs-3g
LIBRI=$FAST/LibriSpeech                   # train-clean-100, dev-clean (copy of sal_final_dataset), test-clean
BUCKET=$W/downstream/data/len_for_bucket
: "${OUT:=$W/downstream/results}"         # small result files (on /mnt/storage, documented)
: "${RUNS:=$FAST/downstream_runs}"         # s3prl expdirs: checkpoints + tensorboard (NVMe)
# Budget chosen from measured step times (PR 0.65 s, ASR 0.47 s per step on the RTX PRO 4000) to fit the
# agreed 3-5 GPU-days for 2 models x 14 settings (layers 0-12 + all) x 4 tasks; see docs/08_downstream.md.
: "${STEPS_PR:=5000}" "${STEPS_ASR:=15000}" "${STEPS_SLURP:=15000}"

declare -A UP=([wav2vec2_base]=wav2vec2_local [hubert_base]=hubert_local
               [wav2vec2_large]=wav2vec2_local [hubert_large]=hubert_local)
declare -A CK=([wav2vec2_base]=$W/downstream/ckpts/wav2vec2_base.converted.pt
               [hubert_base]=$W/downstream/ckpts/hubert_base_ls960.converted.pt
               [wav2vec2_large]=$FAST/models/wav2vec2_large_lv60.converted.pt     # added 10 Nov (docs/08 §large)
               [hubert_large]=$FAST/models/hubert_large_ll60k.converted.pt)
# Large models (24 layers): every 4th layer + the phone/word CCA peak layers + the weighted sum of all layers.
layers_for() {
  case $1 in
    wav2vec2_large) echo "0 4 8 10 12 15 16 20 24 all" ;;   # CCA peaks: phone 15, word 10
    hubert_large)   echo "0 4 8 12 16 20 21 24 all" ;;      # CCA peaks: phone 24, word 21
    *)              echo "0 1 2 3 4 5 6 7 8 9 10 11 12 all" ;;
  esac
}

task_args() {  # sets D (downstream), C (config), O (overrides), TEST (split), BEST (ckpt name)
  case $1 in
    pr)  D=ctc; C=downstream/ctc/libriphone.yaml; TEST=test; BEST=dev-best.ckpt
         O="config.runner.total_steps=$STEPS_PR,,config.downstream_expert.corpus.path='$LIBRI',,config.downstream_expert.corpus.num_workers=8" ;;
    asr) D=asr; C=downstream/asr/config.yaml; TEST=test-clean; BEST=dev-clean-best.ckpt
         O="config.runner.total_steps=$STEPS_ASR,,config.downstream_expert.datarc.libri_root='$LIBRI',,config.downstream_expert.datarc.bucket_file='$BUCKET',,config.downstream_expert.datarc.num_workers=8" ;;
    slurp_scenario|slurp_action)
         D=slurp_classification; C=downstream/slurp_classification/config.yaml; TEST=test; BEST=dev-best.ckpt
         O="config.runner.total_steps=$STEPS_SLURP,,config.runner.eval_step=2000,,config.runner.eval_dataloaders=['dev'],,config.downstream_expert.datarc.label='${1#slurp_}'" ;;
    *) echo "unknown task $1"; exit 1 ;;
  esac
}

one() {
  local task=$1 model=$2 layer=$3 rel="$1/$2/layer_$3${VARIANT:-}"
  # VARIANT=_norm (16 Nov): input features LayerNorm-ed (all: --upstream_feature_normalize; one layer:
  # S3PRL_SELECTED_LAYER_NORM=1, see upstream/interfaces.py), in separate layer_<n>_norm dirs. For runs whose raw
  # features failed to train (wav2vec2-large layer 24 std 0.26; layers 22-23 std ~2000 swamp the weighted sum).
  # VARIANT=_cmvn (26 Nov): per-utterance mean/variance normalisation per dimension of a single layer
  # (S3PRL_SELECTED_LAYER_CMVN=1): layers 23-24 of wav2vec2-large are nearly one constant vector per utterance.
  [[ ${VARIANT:-} == _cmvn ]] && export S3PRL_SELECTED_LAYER_CMVN=1
  # 28 Nov, noise-aware probes / layer-wise fine-tuning (docs/13): _rep = clean retrain (checkpoint here, for the noise
  # test); _mc = frozen upstream, probe trained on clean/20/10/5/0 dB (S3PRL_TRAIN_AWGN_SNRS); _ftmc = the same with
  # the transformer layers below the probed one fine-tuned (-f; CNN frozen by the expert's feature_grad_mult=0;
  # upstream lr ${FT_LR:-5e-5}, probe lr from the config; layers above the probe removed: S3PRL_TRUNCATE_TRAINABLE).
  # 1 Dec: _ftc = the same fine-tuning on clean audio only (control: fine-tuning vs training under noise);
  # _ftmc_s2 = _ftmc with seed 2 (seed variation).
  local ft=() seed=()
  case ${VARIANT:-} in
    _mc|_ftmc|_ftmc_s2) export S3PRL_TRAIN_AWGN_SNRS=clean,20,10,5,0 ;;&
    _ftmc|_ftmc_s2|_ftc) export S3PRL_UPSTREAM_LR=${FT_LR:-5e-5} S3PRL_TRUNCATE_TRAINABLE=1; ft=(-f) ;;&
    _ftmc_s2) seed=(--seed 2) ;;
  esac
  local norm=(); [[ ${VARIANT:-} == _norm ]] && { export S3PRL_SELECTED_LAYER_NORM=1; [[ $layer == all ]] && norm=(--upstream_feature_normalize); true; }
  local dir="$RUNS/$rel" res="$OUT/$rel"
  # 19 Nov: "done" = a metric in test_result.txt (a crashed test leaves the file without one; it is then re-tested)
  grep -q -i -E "(per|wer|acc):" "$res/test_result.txt" 2>/dev/null && { echo "skip $task $model $layer (done)"; return; }
  # 15 Nov (cair server): two queues may share the GPU; a per-run lock keeps them off the same run.
  mkdir -p "$dir"; exec {lk}>"$dir/.lock"
  flock -n "$lk" || { echo "skip $task $model $layer (running in another queue)"; return; }
  grep -q -i -E "(per|wer|acc):" "$res/test_result.txt" 2>/dev/null && { echo "skip $task $model $layer (done)"; return; }
  task_args "$task"
  # wav2vec2-large features do not depend on batch padding (max relative difference 5.5e-6, checked 15 Nov; HuBERT-large
  # 0.16 and wav2vec2-base 1.1 do), so its PR/SLURP runs use a quarter of the batch with 4x more gradient accumulation:
  # the same 32 utterances per optimiser step, in ~1/3 of the GPU memory, so a second queue fits. SMALL_BATCH_W2V2L=0: off.
  if [[ $model == wav2vec2_large && $task != asr && ${SMALL_BATCH_W2V2L:-1} == 1 ]]; then
    case $task in
      pr) O="$O,,config.downstream_expert.corpus.batch_size=4,,config.runner.gradient_accumulate_steps=8" ;;  # default 16 x 2
      *)  O="$O,,config.downstream_expert.datarc.train_batch_size=8,,config.downstream_expert.datarc.eval_batch_size=8,,config.runner.gradient_accumulate_steps=4" ;;  # default 32 x 1
    esac
  fi
  # 28 Nov: the noise experiment (docs/13) uses PR batch 4 x 8 accumulation (32 utterances per step) in all three
  # variants: full fine-tuning at batch 16 does not fit in 12 GB. Same batch across _rep/_mc/_ftmc = comparable.
  case ${VARIANT:-} in _rep|_mc|_ftmc|_ftc|_ftmc_s2) [[ $task == pr ]] && O="$O,,config.downstream_expert.corpus.batch_size=4,,config.runner.gradient_accumulate_steps=8" ;; esac
  local sel=(); [[ "$layer" != all ]] && sel=(-l "$layer")
  mkdir -p "$dir" "$res"; cd "$S3"
  local t0=$SECONDS total last
  total=$(grep -o "total_steps=[0-9]*" <<< "$O" | cut -d= -f2)
  last=$(ls -v "$dir"/states-*.ckpt 2>/dev/null | tail -n 1)
  if [[ -n "$last" && "$(basename "$last" .ckpt)" == "states-$total" ]]; then
    echo "training already finished: $last" >> "$dir/train.log"           # e.g. run survived its queue
  elif [[ -n "$last" ]]; then
    $PY run_downstream.py -m train -e "$last" >> "$dir/train.log" 2>&1     # resume after a hold/interrupt
  else
    $PY run_downstream.py -m train -u "${UP[$model]}" -k "${CK[$model]}" -d "$D" -c "$C" "${sel[@]}" ${norm[@]+"${norm[@]}"} ${ft[@]+"${ft[@]}"} ${seed[@]+"${seed[@]}"} \
        -p "$dir" -o "$O" > "$dir/train.log" 2>&1
  fi
  local ck="$dir/$BEST"   # best-on-dev checkpoint; fall back to the last one if no dev eval ran
  [[ -f "$ck" ]] || ck=$(ls -v "$dir"/states-*.ckpt | tail -n 1)
  echo "evaluated checkpoint: $(basename "$ck")" > "$dir/eval_ckpt.txt"
  # 19 Nov: HuBERT-large SLURP test at batch 32 runs out of memory (a 4.2 GiB allocation on the longest test utterances,
  # 12 GB GPU), so its test uses batch 8 for every layer (training and dev evaluation stay at 32).
  local eo=(); [[ $model == hubert_large && $task == slurp_* ]] && eo=(-o "args.expdir=$dir,,config.downstream_expert.datarc.eval_batch_size=8")
  $PY run_downstream.py -m evaluate -t "$TEST" -e "$ck" ${eo[@]+"${eo[@]}"} > "$dir/test.log" 2>&1
  grep -a -i -E "^$TEST |test.*(per|wer|acc)" "$dir/test.log" | tail -n 3 > "$dir/test_result.txt" || true
  echo "train+test seconds: $((SECONDS - t0))" >> "$dir/test_result.txt"
  # copy the small, human-readable outputs back; checkpoints stay on NVMe
  cp "$dir"/{test_result.txt,eval_ckpt.txt,train.log,test.log,config_*.yaml,args_*.yaml} "$res"/ 2>/dev/null || true
  [[ -f "$dir/log.log" ]] && cp "$dir/log.log" "$res"/
  echo "done $task $model $layer: $(head -n 1 "$dir/test_result.txt")"
}

case "${1:-}" in
  prepare)
    [[ -d "$LIBRI/dev-clean" ]] || cp -r /mnt/storage/puneeth/sal_final_dataset/LibriSpeech/dev-clean "$LIBRI/"
    mkdir -p "$(dirname "$BUCKET")"; cd "$S3"
    # interactive split prompt: 0 = train-clean-100, 3 = dev-clean, 5 = test-clean
    echo "0 3 5" | $PY preprocess/generate_len_for_bucket.py -i "$LIBRI" -o "$(dirname "$BUCKET")" -n len_for_bucket -a .flac --n_jobs 12
    ls "$BUCKET" ;;
  # 25 Nov: run one() as the queue does (in a || list, so set -e does not end it at the first empty `ls` of a
  # fresh run dir); a failure is reported through the exit status.
  one) ( one "$2" "$3" "$4" ) || { echo "FAILED $2 $3 $4"; exit 1; } ;;
  queue)
    i=0
    for task in ${TASKS:-pr slurp_scenario slurp_action asr}; do
      for model in ${MODELS:-wav2vec2_base hubert_base}; do
        for layer in ${LAYERS:-$(layers_for "$model")}; do
          if (( i % ${NWORKERS:-1} == ${WORKER:-0} )); then
            ( one "$task" "$model" "$layer" ) || echo "FAILED $task $model $layer"
          fi
          i=$((i + 1))
        done
      done
    done ;;
  *) echo "usage: $0 {prepare|one TASK MODEL LAYER|queue}"; exit 1 ;;
esac
