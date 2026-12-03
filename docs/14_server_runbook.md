# Moving the project to a new server and resuming

Project: replication of Pasad, Shi & Livescu (ICASSP 2023), layer-wise CCA of self-supervised speech
models, plus downstream tasks and an AWGN-noise extension. Final evaluation: **4 Dec 2026**.
This file describes the state when all runs were stopped (10 Nov 2026, 11:20) and how to continue.
Full documentation: `docs/README.md` (start with `docs/10_final_report.md` and `docs/12_paper_comparison.md`).

---

## 1. Copy everything (one command, run on the OLD server)

The scripts use absolute paths, so everything is copied to the **same paths** on the new server.

One-time preparation on the NEW server (needs sudo once):
```bash
sudo mkdir -p /mnt/storage/puneeth /home/spl-domain/anaconda3/envs
sudo chown -R $USER /mnt/storage/puneeth /home/spl-domain
```

The copy (≈ 480 GB; run it inside `tmux`; if it is interrupted, run the same command again and it resumes):
```bash
rsync -aHR --partial --info=progress2 \
  /mnt/storage/puneeth/sal_project_experiments \
  /mnt/storage/puneeth/sal_final_dataset \
  /home/spl-domain/puneeth_fastdata \
  /home/spl-domain/anaconda3/envs/puneeth-experiments \
  /home/spl-domain/anaconda3/envs/layerwise-ref \
  /home/spl-domain/anaconda3/envs/s3prl-downstream \
  USER@NEW_SERVER:/
```
`-R` keeps each full path, so the files land at exactly the same locations under `/` on the new server.

**Copying only what the remaining work needs, ≈ 44 GB** (used for
`cair-domain@cair.iiit.ac.in:/home/cair-domain/Desktop/rahul/projects`, which had only ≈ 165 GB free; the
full 480 GB copy filled that disk on 13 Nov). Finished work stays on the old server only.

| Sent | Needed for |
|---|---|
| `sal_project_experiments/downstream` (s3prl code, base converted ckpts, results, summary scripts) | large downstream, G3, tables (finished results make the drivers skip done runs) |
| `sal_project_experiments/layerwise_cca` without `features/` (code, configs, samples, results) | large noise CCA |
| `docs/`, `run_unattended_5.sh`, `run_unattended_6.sh`, this file, `MidProject_LayerwiseCCA.pptx` | drivers, docs/report/slides updates |
| `sal_final_dataset/mfa_output`, `simulation_runs/dev_clean_full/awgn` | phone/word targets, noisy dev-clean |
| `puneeth_fastdata/{LibriSpeech,SLURP,models}`, `layerwise_cca_features/mel_ref` | downstream audio, large checkpoints (fairseq + converted), clean mel target |
| `downstream_runs/{asr,pr}/wav2vec2_large`, `downstream_runs/slurp_scenario/wav2vec2_base` | the 2 started large runs, G3 start checkpoints |
| envs `puneeth-experiments`, `s3prl-downstream` | (`layerwise-ref`, the authors' code env, is not needed) |

```bash
rsync -aHR --partial --info=progress2 --exclude='layerwise_cca/features' \
  /mnt/storage/./puneeth/sal_project_experiments/downstream \
  /mnt/storage/./puneeth/sal_project_experiments/layerwise_cca \
  /mnt/storage/./puneeth/sal_project_experiments/docs \
  /mnt/storage/./puneeth/sal_project_experiments/run_unattended_5.sh \
  /mnt/storage/./puneeth/sal_project_experiments/run_unattended_6.sh \
  /mnt/storage/./puneeth/sal_project_experiments/RESUME_ON_NEW_SERVER.md \
  /mnt/storage/./puneeth/sal_project_experiments/MidProject_LayerwiseCCA.pptx \
  /mnt/storage/./puneeth/sal_final_dataset/mfa_output \
  /mnt/storage/./puneeth/sal_final_dataset/simulation_runs/dev_clean_full/awgn \
  /home/./spl-domain/puneeth_fastdata/LibriSpeech \
  /home/./spl-domain/puneeth_fastdata/SLURP \
  /home/./spl-domain/puneeth_fastdata/models \
  /home/./spl-domain/puneeth_fastdata/layerwise_cca_features/mel_ref \
  /home/./spl-domain/puneeth_fastdata/downstream_runs/asr/wav2vec2_large \
  /home/./spl-domain/puneeth_fastdata/downstream_runs/pr/wav2vec2_large \
  /home/./spl-domain/puneeth_fastdata/downstream_runs/slurp_scenario/wav2vec2_base \
  /home/./spl-domain/anaconda3/envs/puneeth-experiments \
  /home/./spl-domain/anaconda3/envs/s3prl-downstream \
  cair-domain@cair.iiit.ac.in:/home/cair-domain/Desktop/rahul/projects/
```
On the new server, skip the `layerwise-ref` check in §2.
The `/./` marks where the kept path starts, so the target gets `projects/puneeth/...` and `projects/spl-domain/...`.
Then, once, on the new server, point the old absolute paths at the copy (the scripts and the conda
environments use them):
```bash
P=/home/cair-domain/Desktop/rahul/projects
sudo mkdir -p /mnt/storage
sudo ln -s $P/puneeth    /mnt/storage/puneeth
sudo ln -s $P/spl-domain /home/spl-domain
```
Without sudo the environments must be rebuilt (§2) and the absolute paths in the scripts changed.

| What | Where | Size |
|---|---|---|
| code, results, docs, slides, authors' code | `/mnt/storage/puneeth/sal_project_experiments` | 108 GB |
| LibriSpeech dev-clean, alignments, noisy dev-clean (AWGN / low-pass), the paper PDF | `/mnt/storage/puneeth/sal_final_dataset` | 11 GB |
| audio for downstream (LibriSpeech, SLURP), large checkpoints, downstream checkpoints, CCA feature cache | `/home/spl-domain/puneeth_fastdata` | ≈ 330 GB |
| the three conda environments | `/home/spl-domain/anaconda3/envs/*` | 20 GB |

On the old server the first disk is NTFS (slow, single-threaded ntfs-3g) and the second is a fast NVMe disk.
On the new server, put `/home/spl-domain/puneeth_fastdata` on the fastest disk you have and keep
**≥ 150 GB free** there (the large-model noise features take 31 GB per model and noise level).

## 2. Check the new server (5 minutes)

```bash
nvidia-smi                                   # a CUDA GPU with >= 24 GB is what the runs were sized for
for e in puneeth-experiments layerwise-ref s3prl-downstream; do
  /home/spl-domain/anaconda3/envs/$e/bin/python -c "import torch; print('$e', torch.__version__, torch.cuda.is_available())"
done
cd /home/spl-domain/puneeth_fastdata/models && sha256sum *.converted.pt   # expect ada77903…d206 (wav2vec2) and 39ad1091…1353 (HuBERT)
```
The environments are called by absolute path (`/home/spl-domain/anaconda3/envs/<env>/bin/python`), so no
`conda activate` is needed. If an environment does not work on the new machine (different CUDA driver or OS),
rebuild it with the same name from `docs/environment/python_<env>.txt` and `pip_freeze_<env>.txt`.

## 3. State when stopped

### Done (results saved, nothing to redo)

| Work | Results | Doc |
|---|---|---|
| Layer-wise CCA (intra, mel, phone, word): wav2vec2-base, HuBERT-base, 2 rand-init, wav2vec2-large, HuBERT-large | `layerwise_cca/results/{intra,mel,phone,word}/<model>.csv` | docs/05, 09, 10 |
| Authors' code on the same 5 models, cross-check | `reference/layerwise-analysis/logs/` | docs/07 |
| Downstream, base models: PR, ASR, SLURP-scenario, SLURP-action, layers 0–12 + all (112 runs) | `downstream/results/`, tables `downstream/summary/*.csv` | docs/08 |
| Spearman ρ CCA vs downstream; layer-weight analysis | `downstream/summary/spearman.csv`, `layer_weights.csv` | docs/08, 12 |
| Noise CCA, base models: AWGN 20/10/5/0 dB, phone + word + mel | `layerwise_cca/results/{phone,word,mel}/<model>__awgn<snr>.csv` | docs/11 |
| Comparison with the paper and list of gaps G1–G7 | — | docs/12 |
| Slides (`MidProject_LayerwiseCCA.pptx`) and reading report | project folder / claude.ai artifacts | — |

### Stopped part-way (each resumes or restarts by itself; nothing to clean up)

| Job | State | What happens on restart |
|---|---|---|
| Large-model downstream (`run_unattended_5.sh`) | only 2 runs had started: ASR wav2vec2-large L0 at step 500, PR wav2vec2-large L0 at step 300 | resumes from those checkpoints, then runs everything else |
| Large-model noise CCA, 10 dB | wav2vec2-large features extracted (CCA not finished); HuBERT-large extraction incomplete | finished parts are skipped; the HuBERT-large extraction is redone |

### Not started yet

| Job | Script | Status |
|---|---|---|
| G3: wav2vec2-base SLURP-scenario trained longer (15k → 50k steps) | `downstream/run_slurp_long.sh` (driver `run_unattended_6.sh`) | written, **not yet tested** — smoke-test first (§4 step 3) |
| Large-model noise CCA at 20, 5, 0 dB | `layerwise_cca/scripts/run_noise.sh` | needs disk space (§4 step 2) |
| Downstream under noise: clean-trained heads evaluated on AWGN test-clean / SLURP-test | to be written | needs noisy test sets |
| IC task (Fluent Speech Commands), gap G1 | — | the dataset is not available; see docs/12 |

## 4. Resume, in this order

All commands from `/mnt/storage/puneeth/sal_project_experiments`. Every driver is started detached, so it
survives logout; progress goes to `/home/spl-domain/puneeth_fastdata/unattended.log`.

**Step 1 — large-model downstream (GPU, the longest job: ≈ 6 days)**
```bash
setsid nohup bash run_unattended_5.sh > /home/spl-domain/puneeth_fastdata/batch5.nohup 2>&1 < /dev/null & disown
```
Two queues share the GPU: ASR (≈ 7 h per run) and PR → SLURP-scenario → SLURP-action (PR ≈ 4.6 h per run).
Layers: wav2vec2-large 0 4 8 10 12 15 16 20 24 all; HuBERT-large 0 4 8 12 16 20 21 24 all.

**Step 2 — large-model noise CCA (CPU, with ≈ 12 min of GPU per extraction)**
```bash
cd layerwise_cca
VARIANTS="wav2vec2_large hubert_large" CONDS="awgn10" \
  setsid nohup bash scripts/run_noise.sh > logs/noise_run_large.log 2>&1 < /dev/null & disown
```
**With little free disk (e.g. the cair server)** run one model and noise level at a time and drop its
features as soon as its three CSVs exist (peak ≈ 31 GB instead of ≈ 190 GB):
```bash
cd layerwise_cca; FEAT=/home/spl-domain/puneeth_fastdata/layerwise_cca_features
cat > /tmp/noise_large.sh <<'EOF'
for c in awgn10 awgn20 awgn5 awgn0; do for v in wav2vec2_large hubert_large; do n=${v}__$c
  ls results/{phone,word,mel}/$n.csv >/dev/null 2>&1 || VARIANTS=$v CONDS=$c bash scripts/run_noise.sh
  ls results/{phone,word,mel}/$n.csv >/dev/null 2>&1 && rm -rf "$FEAT/$n"
done; done
EOF
FEAT=$FEAT setsid nohup bash /tmp/noise_large.sh > logs/noise_run_large.log 2>&1 < /dev/null & disown
```
Otherwise (plenty of disk): after it finishes, repeat with `CONDS="awgn20 awgn5 awgn0"` if there is ≥ 190 GB free; otherwise first delete
the feature folders of finished conditions (`/home/spl-domain/puneeth_fastdata/layerwise_cca_features/*__awgn*`,
≈ 16 GB per base and 31 GB per large model). Their CSV results are kept, and the features can be
regenerated in minutes.

**Step 3 — G3, longer wav2vec2 SLURP training (GPU, ≈ 2.5 days)**
Smoke-test the resume path first (about 5 minutes; it writes to a separate test folder):
```bash
cd downstream/s3prl/s3prl && export PYTHONPATH=$PWD/..
T=/home/spl-domain/puneeth_fastdata/g3_smoke; mkdir -p $T
cp /home/spl-domain/puneeth_fastdata/downstream_runs/slurp_scenario/wav2vec2_base/layer_7/{states-15000,dev-best}.ckpt $T/
/home/spl-domain/anaconda3/envs/s3prl-downstream/bin/python run_downstream.py -m train -e $T/states-15000.ckpt \
  -o "args.expdir=$T,,config.runner.total_steps=15020,,config.runner.save_step=10"
ls $T     # expect states-15020.ckpt; then: rm -r $T
```
If that works, either start G3 straight away (when the GPU has free memory) or let it wait for the ASR queue:
```bash
cd /mnt/storage/puneeth/sal_project_experiments
setsid nohup bash run_unattended_6.sh > /home/spl-domain/puneeth_fastdata/batch6.nohup 2>&1 < /dev/null & disown   # waits for the batch-5 ASR queue
# or immediately:  bash downstream/run_slurp_long.sh slurp_scenario wav2vec2_base
```
Results go to `downstream/results_long/`; the original 15k results stay unchanged.

**Step 4 — after the runs:** regenerate the tables and update the docs.
```bash
/home/spl-domain/anaconda3/envs/puneeth-experiments/bin/python downstream/summarize.py      # base tables + Spearman
/home/spl-domain/anaconda3/envs/s3prl-downstream/bin/python downstream/layer_weights.py
```
`summarize.py` covers the base models only; extend `MODELS` and the layer lists for the large models.

## 5. Things to know

- **Watching progress:** `tail -f /home/spl-domain/puneeth_fastdata/unattended.log`; per-run logs are
  in `/home/spl-domain/puneeth_fastdata/downstream_runs/<task>/<model>/layer_<n>/train.log`.
- **Stopping safely:** kill the driver scripts first, then the Python jobs, then check
  `pgrep -fa run_downstream.py`. Killed s3prl runs leave **orphaned data-loader workers** (parent PID 1)
  that keep holding GPU memory and make the next runs fail with out-of-memory. Kill them before restarting.
- **Re-running is safe:** finished runs are skipped (a run counts as finished when its
  `downstream/results/.../test_result.txt` has a metric); interrupted runs resume from their last
  `states-*.ckpt`.
- **GPU sharing:** two training queues plus one test pass fit in 24 GB; a third training job does not.
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set by the drivers to reduce fragmentation.
- **Do not edit a driver script while it runs:** bash reads scripts while executing them.
- **Plan to 4 Dec** (docs/10_final_report.md §11): large-model downstream and noise CCA → G3 → downstream
  under noise → report and slides by ≈ 1 Dec.

---

## 6. Resumed on the cair server, 14 Nov 2026 (read this first on this machine)

**How this machine differs from §1–§5**

| | Assumed in §1–§5 | Here |
|---|---|---|
| Old paths | `sudo ln -s` | no sudo. Every command goes through **`bash on_cair.sh <command>`**, which bind-mounts the copy onto `/mnt/storage/puneeth` and `/home/spl-domain` (bubblewrap, no root) |
| GPU | 24 GB, two queues + a test pass | **RTX 5070, 12 GB**: one training run at a time (below) |
| CPU | — | i7-14700 held at **800 MHz on all cores** (max 5.3 GHz); a Python loop runs ≈ 8× slower than it should. CPU-only work (the CCA) is ≈ 8× slower than on the old server. Needs sudo or the console to fix (Dell thermal policy / thermald; the power profile is "balanced" and cannot be changed without admin rights) |
| fairseq | editable install at `src/fairseq` (0.12.2) | `src/` was not copied. The noise extraction uses `reference/pckg/fairseq` (commit 0b54d9f) through `PYTHONPATH`. Check: the first 30 phone and 14 word CCA values of `wav2vec2_large__awgn10` are identical to the old server's partial logs (`layerwise_cca/logs/noise_old_server/`) |
| Disk | ≥ 150 GB free | 34–65 GB free; the noise CCA keeps one 31 GB feature folder at a time |

**Running now (all detached; progress in `puneeth_fastdata/unattended.log`)**

| Job | Started with | Order / notes |
|---|---|---|
| GPU chain | `run_unattended_5_cair.sh asr`, then `run_cair_chains.sh A` | large ASR (19 runs) → ASR retry pass → large PR → large SLURP-scenario → `run_unattended_6_cair.sh` (layer-10 fix + G3) → downstream under noise for ASR, PR, SLURP-scenario → large SLURP-action → metric sweep → downstream under noise for the rest |
| Large noise CCA | `layerwise_cca/scripts/run_noise_large_lowdisk.sh`, then `run_cair_chains.sh B` (retry pass) | awgn 10, 20, 5, 0 dB × wav2vec2-large, HuBERT-large; extraction on the GPU beside the training run (2.8 GB), CCA on the CPU |

Restart after a reboot or a stop (finished work is skipped, interrupted runs resume):
```bash
cd /home/cair-domain/Desktop/rahul/projects/puneeth/sal_project_experiments; F=../../spl-domain/puneeth_fastdata
setsid nohup bash on_cair.sh bash run_unattended_5_cair.sh asr > $F/batch5.nohup 2>&1 < /dev/null & disown
setsid nohup bash on_cair.sh bash run_cair_chains.sh A > $F/chainA.nohup 2>&1 < /dev/null & disown
(cd layerwise_cca && setsid nohup bash ../on_cair.sh bash scripts/run_noise_large_lowdisk.sh >> logs/noise_run_large.log 2>&1 < /dev/null & disown)
```

**Measured on 14 Nov (why the GPU runs one training job at a time)**

| Job | GPU memory | Speed |
|---|---|---|
| ASR wav2vec2-large, batch 32 | 7.5 GB | ≈ 1.1 s/step alone; ≈ 2 s/step while a second training job runs |
| noise feature extraction, large model | 2.8 GB | 34 min beside ASR (ASR slows by ≈ 5–10 %) |
| SLURP wav2vec2-base, batch 32 / 16×2 / 8×4 (batch × gradient accumulation) | > 4.7 / 3.9 / 2.2 GB | 0.6–0.7 s/step beside ASR |
| PR wav2vec2-large, batch 4×8 | 3.3 GB | 3.9 s/step beside ASR |
| SLURP wav2vec2-large, batch 8×4 | 3.3 GB | 1.15 s/step beside ASR |

A second training job does not finish the whole set sooner (the GPU is already at 100 %), and the default batch sizes do not fit two at once.

**Findings to carry into docs/08 and docs/12**

1. **s3prl skips a training batch on CUDA out-of-memory** and only prints `CUDA out of memory at step N`. The optimiser still does all its steps, but the skipped batches are the long ones. On the old server (shared GPU) many base runs lost batches: count per run with `grep -a -c "CUDA out of memory" downstream/results/<task>/<model>/layer_<n>/train.log`. Largest counts: PR HuBERT-base L4 5,848; ASR wav2vec2-base L11 3,895; SLURP-scenario wav2vec2-base L0 2,516; 76 of 112 runs have at least one. The drivers here log the counts at the end of each chain.
2. **wav2vec2-base results depend on the batch size (padding).** The stored 15k dev-best checkpoint of SLURP-scenario layer 7 gives test accuracy 0.347 at test batch 32 (the setting of all base results), 0.392 at batch 8, 0.420 at batch 1. So G3 keeps batch 32 for training and testing, and part of the low wav2vec2 SLURP accuracy (gap G3) is a padding effect, not only under-training.
3. **wav2vec2-base SLURP-scenario layer 10 was not a 15k run:** it stopped at step 8,000 on 31 Oct and its test accuracy (0.199) was taken from that. All other 111 base runs reached their step budget. `run_unattended_6_cair.sh` finishes it to 15k; the old files move to `downstream/results_superseded/`. The base tables and Spearman ρ for wav2vec2 SLURP-scenario must be regenerated afterwards (§4 step 4).
4. The G3 smoke test (§4 step 3) passed here, and one full train → test → result pass of `run_slurp_long.sh` was checked.

**Downstream under noise (written and tested 14 Nov; runs inside the GPU chain)**

- `downstream/run_noise_eval.sh` tests every finished clean-trained probe on AWGN test audio at 20/10/5/0 dB, with the same checkpoint and test batch size as its clean test. Results: `downstream/results_noise/<task>/<model>/layer_<n>/awgn<snr>.txt`; log: `puneeth_fastdata/downstream_noise_eval.log`.
- The noise is added inside s3prl's test loop when `S3PRL_EVAL_AWGN_SNR=<dB>` is set (`downstream/s3prl/s3prl/downstream/runner.py`; no effect when unset, never during training). Definition = the noisy dev-clean of docs/11, checked on its files: y = x + n, Gaussian n, SNR over the whole utterance (measured 10.00 / 0.00 dB), no rescaling. No noisy test sets are written to disk.
- Test (wav2vec2-base SLURP-scenario layer 7, test batch 8): 0.392 clean → 0.192 at 10 dB.
- **Only checkpoints that are on this machine are evaluated:** all large-model runs, and wav2vec2-base SLURP-scenario. The other base probes (PR, ASR, SLURP-action, HuBERT-base SLURP-scenario) stayed on the old server. To include them, copy their best checkpoints (≈ 15 GB, mostly ASR; free disk first, see below), run on the OLD server:
  ```bash
  rsync -aHR --partial --info=progress2 --include='*/' --include='*best*.ckpt' --include='eval_ckpt.txt' --exclude='*' \
    /home/./spl-domain/puneeth_fastdata/downstream_runs cair-domain@cair.iiit.ac.in:/home/cair-domain/Desktop/rahul/projects/
  ```
  then `bash on_cair.sh bash downstream/run_noise_eval.sh` (after the GPU chain, or it halves the training speed).
- Disk: 34 GB free while a 31 GB noise-CCA feature folder exists; the large ASR runs add ≈ 1 GB each. `reference/save` (36 GB, features of the authors'-code run, also on the old server) is not used by anything left to do.

**CPU held at 800 MHz — what was tried on 14 Nov**

- Done with sudo by the user: `thermald` stopped, RAPL-MMIO limit 65 W → 200 W, power profile and governor → performance. All took effect; the frequency stayed at 800 MHz.
- It stays at 800 MHz with every job paused and the GPU idle for 30 s, with the CPU at 56–60 °C and no kernel throttle events. So the firmware / embedded controller holds it (a PROCHOT-type signal), not Linux and not the current load. Sensors at the time: Dell "Ambient" 59 °C, "Video" 76 °C, CPU fan ≈ 750 rpm; the GPU power limit is set to 180 W (default 250 W).
- Still to check (needs sudo or the console): the MSR state (`sudo rdmsr -a 0x1FC`, `0x19C`, `0x1B1` from msr-tools), the power-supply rating against the added RTX 5070, BIOS thermal settings, a reboot.

**GPU memory of the ASR run grows (seen 14 Nov 04:52):** after a long batch the wav2vec2-large ASR process holds 9.7 GB (7.5 GB before), leaving 2.1 GB, less than the 2.8 GB a large-model noise extraction needs. `layerwise_cca/scripts/02_extract_representations.py` therefore waits (up to 8 h) until 3.3 GB are free before a large-model extraction, which normally happens when the next training run starts as a new process. `LWCCA_GPU_FREE_MIB=0` switches the wait off.

**Speed-up without changing any result (14 Nov 22:15): skip the encoder layers above the selected one.**
A probe on layer L reads only hidden state L of the frozen upstream model, but s3prl computed all 24 (or 12) layers for every batch. `downstream/s3prl/s3prl/downstream/_truncate_upstream.py` (called from `runner.py` when the upstream is built) removes the layers above L. Checked on wav2vec2-large (L12), HuBERT-large (L0) and wav2vec2-base (L7): hidden state L is bit-identical with and without it; new runs, resumed runs and the all-layers runs (nothing removed) were tested. It applies to every run that starts after 22:15 on 14 Nov (ASR wav2vec2-large layers 0, 4, 8, 10 ran without it; their features are the same). `S3PRL_NO_TRUNCATE=1` switches it off.

**Second GPU queue (15 Nov 17:42): `run_cair_slot2.sh`** — wav2vec2-large PR → SLURP-scenario → SLURP-action beside chain A.
- Possible because wav2vec2-large features do not depend on batch padding (a short utterance alone vs padded next to a 3× longer one: max relative difference 5.5e-6; HuBERT-large 0.16, wav2vec2-base 1.1). So its PR/SLURP runs use a quarter of the batch with 4× the gradient accumulation (PR 4 × 8 instead of 16 × 2, SLURP 8 × 4 instead of 32 × 1): the same 32 utterances per optimiser step, equivalent results. HuBERT-large and wav2vec2-base keep their batch sizes. Switch: `SMALL_BATCH_W2V2L=0`.
- `run_downstream_base.sh` takes a per-run lock (`flock` on `<run dir>/.lock`), so chain A and slot 2 never run the same run; whichever reaches a run first does it.
- Measured: ASR 1.19 → 1.50 s/step, PR 1.05 s/step at 1.9 GB; together 9.5 GB of 12.
- Watchdog in `run_cair_slot2.sh`: any new `CUDA out of memory` line in a `downstream_runs` training log stops slot 2 (log line "SLOT 2 STOPPED by its watchdog"); its run is resumed later by chain A. Peak memory per process: `puneeth_fastdata/slot2_watchdog.log`. The watchdog does not look at `downstream_runs_long` (G3).
- First attempt (17:33) resumed the old server's PR layer-0 checkpoint, which keeps batch 16; beside ASR it lost 2,347 batches in 170 steps and was stopped. It is in `downstream_runs_aborted/pr_wav2vec2_large/`; layer 0 restarted from step 0 at batch 4 × 8.

### 6.x 16 Nov: failed large ASR runs and the normalised reruns
- Slot 2 stopped itself on Sun 15 18:26 (watchdog): one OOM-skipped batch in `asr/wav2vec2_large/layer_24` (step 8440 of 15000, negligible). It was not restarted: the ASR queue is now on HuBERT-large, which uses ~7.4 GB alone and is the tightest fit. PR wav2vec2_large layer_0 stopped at step 2300; chain A resumes it from that checkpoint, which keeps the small batch.
- wav2vec2-large ASR layer 24 (test WER 98.4 %) and all (99.6 %) did not train (dev WER never below ~100 %, CTC blank collapse). Per-layer feature std on one dev-clean utterance: layers 0-21 4.6-28, layers 22-23 1200-2200, layer 24 0.26 (after the final LayerNorm). HuBERT-large: 3.7-33, layer 24 0.25. Layer 24 phone CCA is 0.71 (layer 0: 0.54 with 33.6 % WER), so the failure is optimisation, not missing information. The huge layers 22-23 swamp the unnormalised weighted sum.
- Fix, kept separate from the protocol runs: `VARIANT=_norm bash downstream/run_downstream_base.sh one asr MODEL LAYER` writes `layer_<n>_norm`; "all" adds SUPERB's `--upstream_feature_normalize`, single layers use `S3PRL_SELECTED_LAYER_NORM=1` (new opt-in branch in `s3prl/upstream/interfaces.py` Featurizer.forward; backup of the original in the session scratchpad). `run_noise_eval.sh` sets the variable for `_norm` dirs.
- `run_cair_rerun_norm.sh` (started 16 Nov, waits for chain A) reruns every large ASR run with WER > 50 % this way (2 passes), then their noise evaluation. Report both numbers: raw features (protocol) and normalised.
- 18 Nov: large ASR finished for both models (Tue 17 09:42); large PR almost (hubert_large 24, all left). HuBERT-large layer 24 trained normally (ASR 4.76 %), wav2vec2-large PR layer 24 failed too (PER 0.978; PR all is fine, 0.052). `run_cair_rerun_norm.sh` was widened: any large run worse than layer 0 of its task/model is rerun as `_norm` (now 3: ASR 24, ASR all, PR 24). Slot 2 stopped a second time (Mon 16 16:25, one OOM skip in asr hubert_large layer_20); `run_cair_slot2_later.sh` restarts it once large PR is done (both queues then run small-batch wav2vec2-large SLURP).
- 19 Nov: HuBERT-large SLURP-scenario: every test (batch 32) crashed with CUDA OOM (one 4.2 GiB allocation, longest test utterances), leaving test_result.txt without a metric; training alone also skips ~30 of 15000 batches (dev eval at 32 works). Fix: HuBERT-large SLURP tests (clean and noise) use eval batch 8 for every layer; one() counts a run as done only when test_result.txt has a metric, so chain A's second `rest` pass re-tests them (layer_0 also resumes training from states-1750, it crashed in tqdm). Slot 2 stopped a third time (Thu 19 11:40; it had wav2vec2-large SLURP all at states-9750, resumed by a queue later); `run_cair_slot2_later.sh` now waits for chain A to train wav2vec2-large SLURP-action.
- 22 Nov: SLURP-scenario (both large), batch 6 (layer-10 fix: 0.199 -> 0.238; G3 50k steps: every wav2vec2-base layer +0.03-0.08, best L8 0.415, all 0.389, results in downstream/results_long), and noise tests for ASR/PR/SLURP-scenario (304 files incl. the base checkpoints present here) are done. SLURP-action large started Sun 22 06:39. Slot 2's Thu 19 start was premature (the launching shell's command line contained the pgrep pattern) and stopped at once; restarted Sun 22. The rerun queue also takes wav2vec2-large "all" on SLURP (scenario 0.356 vs 0.638 at L12).
- 23 Nov: SLURP-action (both large) and the sweep finished Mon 23 18:14; chain A is on its final noise evaluation, then `run_cair_rerun_norm.sh` (7 reruns incl. SLURP-action L24 0.290 < L0 0.299), then `run_cair_final_summary.sh` regenerates all tables/figures. Analysis code (backups `*.bak_1123`): `downstream/summarize.py` now covers all 4 models, `_norm` rows + rho_norm, G3 as task `slurp_scenario_50k`, `noise_results.csv` and `spearman_noise.csv` (rho between CCA at an SNR and task score at that SNR); `downstream/layer_weights.py` covers large models (base rows kept from the old-server CSV where checkpoints are not here); new `downstream/plot_summary.py` (fig6_cca_vs_task, fig7_best_vs_all, noise_downstream, noise_peak, layerwise_cca/results/plots/noise_cca). Headline: mean rho layer weights vs task 0.665, CCA-word 0.885 over 15 pairs (paper 0.66 / 0.90).
- 23 Nov (evening): `run_cair_rerun_norm.sh` runs its 5 PR/SLURP reruns in two parallel lanes (small batch), then the 2 ASR reruns alone. New `run_cair_extra_layers.sh` (gap G2) follows: wav2vec2-large layers 2, 6, 14, 18 on PR, SLURP-scenario, SLURP-action (12 runs, two lanes), their noise tests, then regenerates the summary. `summarize.py` now finds the large models' layers from the result dirs.
- 25 Nov: the 23 Nov reruns all failed instantly: `run_downstream_base.sh one` exited under `set -e`/`pipefail` at `last=$(ls -v .../states-*.ckpt | tail -n 1)` on a fresh dir (queue mode was unaffected: it calls one() in a `||` list). Fixed (`one)` now runs `( one ... ) || exit 1`). G2 extra layers (wav2vec2-large 2/6/14/18 x PR/SLURP x2) finished Tue 24 with two lanes, but with 4272 OOM skips: slurp_action L6 4106 (from step 1; moved to `results_superseded/`, `results_noise_superseded/`, `downstream_runs_aborted/`, redone alone), pr L18 139 (0.35 %, kept), others <= 11. Two lanes are not safe for deep wav2vec2-large layers. `run_cair_rerun_norm.sh` rewritten: one run at a time (L6 redo, ASR 24/all, PR 24, SLURP 24/all x2), FAILED logged if no metric, then noise tests and summary regeneration.
- 26 Nov: `_norm` reruns finished Thu 26 15:46 (0 OOM except ASR all 64): all-layers is fixed by --upstream_feature_normalize (ASR 99.56 -> 4.50 % WER, SLURP-scenario 0.356 -> 0.591, SLURP-action 0.412 -> 0.531), layer 24 is not (ASR 99.99 %, PR 0.908, SLURP 0.103 / 0.290 = same as raw, majority class). Diagnosis (3 dev-clean utterances, CPU): at wav2vec2-large layers 23-24 every frame is nearly the same vector (mean frame-frame cosine 0.99, top PC 63-81 % of variance, time-varying std 3-6 % of total; layers 12/20: 0.26-0.40, 8-10 %, 72 %). Per-frame LayerNorm cannot remove a component shared by all frames; CCA centres each dimension, so it sees the small varying part (phone CCA 0.71). New `VARIANT=_cmvn` (S3PRL_SELECTED_LAYER_CMVN=1 in upstream/interfaces.py: per-utterance mean/variance normalisation per dimension over real frames). `run_cair_extra_asr.sh` (started Thu 26 16:34): L24_cmvn ASR, PR, SLURP-scenario, then G2 ASR layers 14, 18, 6, 2, then noise tests and summary (summarize.py lists `_cmvn` rows).
- 28 Nov: CMVN result: layer 24 with per-utterance CMVN trains (ASR 9.84 % WER, PR 0.181) except SLURP (0.058: mean pooling of a mean-removed sequence is ~0). G2 ASR layers done (2: 26.1, 6: 18.4, 14: 4.87, 18: 5.10). Full noise analysis: `downstream/noise_analysis.py` -> `downstream/summary/noise/`, written up in docs/11. New experiment (docs/13): base models, PR, layers 4-12, conditions `_rep` (clean retrain), `_mc` (noise-trained probe), `_ftmc` (layers below the probe fine-tuned under noise; new runner options S3PRL_TRAIN_AWGN_SNRS, S3PRL_UPSTREAM_LR, S3PRL_TRUNCATE_TRAINABLE), batch 4x8 for all; `run_cair_noise_ft.sh` started Sat 28 23:36 (phase 1 two lanes, phase 2 alone, no new run after Tue 1 Dec 20:00), analysis `downstream/noise_ft_analysis.py` -> `downstream/summary/noise_ft/`. All results due 2 Dec.
- 30 Nov: noise experiment (docs/13) finished Mon 30 15:42, 30/30 runs, 0 OOM; fine-tuning below the probe under noise recovers almost all noisy PER (best layer 0 dB: 12.8 / 11.6 % vs frozen 81.3 / 63.6) and makes L12 the best layer (docs/13 §2b). Result audit (`downstream/audit_runs.sh`, `audit_noise.sh`, docs/13 §2c): SLURP-action HuBERT-large L0 had been tested from states-1750 after a watchdog stop; SLURP-scenario wav2vec2-base L0 and ASR HuBERT-base L0 had 14-16 % OOM-skipped batches. `run_cair_fix_1130.sh` (started Mon 30 15:42) reruns these 3 alone, their noise tests, then regenerates all summaries; old dirs in `*_superseded_1130`. No new run after Tue 1 Dec 14:00.
- 1 Dec: `run_cair_fix_1130.sh` finished Mon 30 19:28 (reruns changed nothing material: HuBERT-large SLURP-action L0 29.24 -> 29.69, wav2vec2-base SLURP-scenario L0 21.71 -> 21.67, HuBERT-base ASR L0 32.78 -> 32.23 WER; all 0 OOM). HuBERT-large official-code comparison done (`reference/compare_hubert_large.py`; peaks identical). Docs 08, 10, 12, 13 updated with the final results; slides updated (24 slides, same deck link). New: `run_cair_ft_control.sh` (started Tue 1 20:46): `_ftc` (fine-tuning on clean audio, L12/L8) and `_ftmc_s2` (seed 2, L12), both base models, then `noise_ft_analysis.py` (-> `controls.csv`); no new run after Wed 2 Dec 09:00. Code: variants `_ftc`, `_ftmc_s2` in `run_downstream_base.sh`; test-noise seed fixed to 1337 (`S3PRL_EVAL_AWGN_SEED`, runner.py + run_noise_eval.sh); backups `*.bak_1201`.
