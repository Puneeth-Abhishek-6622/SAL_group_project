# Step 8 — Downstream Task Evaluation (checklist §8; paper Sec. 4 and 5.3)

**Status (1 Dec 2026):** all runs finished and audited. Final tables: section "Final state" at the end and `downstream/summary/`.
**Scope (your decisions, 2026-10-28):**
- **reduced-step SUPERB** for PR, ASR, SLURP-scenario and SLURP-action;
- **IC (Fluent Speech Commands) skipped**, because it needs a licence registration;
- models: wav2vec2-base and HuBERT-base;
- every layer 0–12, plus the "all-layers" learnable weighted sum (paper Fig. 7).

## 1. Framework
| Item | Value |
|---|---|
| Toolkit | **s3prl v0.4.17** (commit `a03430cc`), the paper's prescribed framework ("we use the s3prl toolkit"). Cloned to `downstream/s3prl`, installed editable with `--no-deps` |
| Env | **`s3prl-downstream`** (clone of `puneeth-experiments`: torch 2.14 + CUDA 13, needed for Blackwell) + `transformers<5`, `editdistance`, `tensorboard(X)`, `soxr`, `setuptools<81`. Freeze: `environment/pip_freeze_s3prl-downstream.txt` |
| Upstreams | `wav2vec2_local` / `hubert_local` with s3prl-converted copies of **the same checkpoints** (`downstream/ckpts/*.converted.pt`, SHA-256 recorded) |
| Layer selection | `-l N` picks `hidden_states[N]`. **Verified identical to our CCA `layer_N`** (max \|diff\| ≤ 0.002, which is float16 storage; corr 1.000000) for N = 0, 1, 6, 12 and both models. So "layer N" means the same representation in the CCA and downstream analyses. "all" = s3prl's weighted-sum featurizer |
| Frozen upstream | s3prl default (`upstream_trainable` off) |

### Local s3prl patches (all in `environment/patches/`)
1. `s3prl/_torchaudio_compat.py`, imported by `s3prl/__init__.py`. torchaudio 2.11 removed `load`, `info` and `set_audio_backend`; the shim restores them on top of soundfile with the same return conventions. It also adds stubs for the removed `sox_effects` and `backend` submodules, which are imported only by upstreams and downstreams we do not use.
2. `preprocess/generate_len_for_bucket.py`: lengths come from `soundfile.info().frames` (equal to `torchaudio.info().num_frames`).
3. `run_downstream.py` and `downstream/runner.py`: `torch.load(..., weights_only=False)` for s3prl's own training checkpoints (torch ≥ 2.6 default changed).
4. **New downstream `slurp_classification`** (dataset, expert, config): the **SUPERB IC head copied from `fluent_commands`**, i.e. Linear(768 → 256) → UtteranceLevel MeanPooling → Linear(n classes). It predicts one SLURP label (`scenario` or `action`), with the same optimiser (Adam 1e-4) and batch size (32). This is the paper's "same downstream classifier architecture as for the IC task of SUPERB".

## 2. Data (stored on the NVMe ext4 disk, approved 2026-10-28)
`/mnt/storage` is NTFS mounted through single-threaded **ntfs-3g**. Unpacking or copying SLURP's 140k small files there stalled every job on the machine for about 5 hours. The downstream audio and the s3prl run directories (checkpoints, TensorBoard) therefore live in `/home/spl-domain/puneeth_fastdata/` (about 27 GB). Results and logs are copied back to `downstream/results/`.

| Dataset | Source | Verification | Counts |
|---|---|---|---|
| LibriSpeech train-clean-100 | openslr.org/12 | gzip integrity; official size 6,387,309,499 B | 28,539 utterances |
| LibriSpeech test-clean | openslr.org/12 | gzip integrity | 2,620 |
| LibriSpeech dev-clean | copy of `sal_final_dataset/LibriSpeech/dev-clean` | | 2,703 |
| SLURP real + synthetic audio | Zenodo 4274930 (licence CC BY-NC 4.0, research use) | **MD5 verified** (`9efc0f05…`, `6186b4d2…`) | 72,395 + 69,257 flac |
| SLURP text / splits | github.com/pswietojanski/slurp `dataset/slurp/*.jsonl` | | train 119,881 recordings (train + train_synthetic); dev 8,690; test 13,078; **0 missing audio**; 18 scenarios, 54 actions |

- The ASR length buckets come from s3prl's `generate_len_for_bucket.py`: train-clean-100 28,539, dev-clean 2,703 and test-clean 2,620 rows.
- Downloads used `downstream/pdl.sh` (8 parallel byte ranges, per-part resume, size and MD5 checks). Single connections kept dropping (curl exit 18) or slowing to 50–180 KB/s.

## 3. Tasks and protocol
| Task | s3prl downstream / config | Head | Train / dev / test | Metric | SUPERB steps | **Our steps** |
|---|---|---|---|---|---|---|
| PR | `ctc` / `libriphone.yaml` | linear (`FrameLevel`), CTC over phonemes (g2p lexicon) | train-clean-100 / dev-clean / test-clean | PER ↓ | 100k | **5k** |
| ASR | `asr` / `config.yaml` | 2-layer BiLSTM 1024, char CTC, **no LM** (`decoder_type: None`) | same | WER ↓ | 200k | **15k** |
| SLURP-scenario | `slurp_classification` | IC head | SLURP train / devel / test | accuracy ↑ | (IC: 200k) | **15k** |
| SLURP-action | `slurp_classification` (label = action) | IC head | same | accuracy ↑ | (IC: 200k) | **15k** |

- All other hyper-parameters (learning rates, batch sizes, SpecAugment for ASR, gradient accumulation for PR) are s3prl's SUPERB defaults.
- Model selection: the checkpoint with the best **dev** score is evaluated once on **test**. That is s3prl's `save_best_on` / `dev-best.ckpt`; for ASR, `dev-clean-best.ckpt`.

### Why fewer steps (documented deviation)
| | PR | ASR |
|---|---|---|
| measured s/step (RTX PRO 4000, shared) | 0.62–0.65 | 0.47 |
| SUPERB-length runs × 28 (13 layers + all, × 2 models) | ≈ 500 GPU-h | ≈ 730 GPU-h |

That is far beyond the agreed 3–5 GPU-days. The reduced budgets keep the number of passes over the data reasonable: PR 5k × 32 utterances ≈ 5.6 epochs of train-clean-100, ASR 15k × 32 ≈ 17 epochs, SLURP 15k × 32 ≈ 4 epochs. **Absolute error rates will be higher than in the paper / SUPERB.** The analysis the paper draws from these runs (§5.3, Fig. 5: Spearman ρ between layer-wise CCA and layer-wise task scores) depends on the *ranking* of layers.

### Scheduling
- One PR run reserves about 16 GB of the 24 GB GPU, so two LibriSpeech runs cannot share it.
- **Worker A** runs PR, then ASR. **Worker B** runs SLURP-scenario, then SLURP-action, once the CCA feature extractions have freed the GPU.
- Driver: `downstream/run_downstream_base.sh` (`prepare`, `one TASK MODEL LAYER`, `queue`; finished runs are skipped).
- Smoke test (PR, layer 6, 300 steps): **test PER 0.132**. The full train → best-dev checkpoint → test → parsed-result chain works.

## 4. Outputs
`downstream/results/<task>/<model>/layer_<N|all>/` holds:
- `test_result.txt` (test metric and runtime);
- `eval_ckpt.txt`;
- `train.log`, `test.log`, `log.log`;
- the s3prl config and args YAML.

Checkpoints stay in `/home/spl-domain/puneeth_fastdata/downstream_runs/`.

## 5. Run log
- 2026-10-28 16:23: queue started. The first PR run (wav2vec2, layer 0) slowed to about 7 s/step while NTFS-heavy CCA extraction ran, and all jobs ended with the session at 21:33 (step 2,257 / 5,000). The partial runs were moved to `downstream_runs_aborted/`.
- 2026-10-29: CCA features moved to NVMe; the queue restarts automatically once our 4 CCA extractions finish.

## 6. Spearman analysis (checklist §9)
*(after all runs: ρ between CCA-phone / CCA-word and 100−PER, 100−WER and accuracy, per model and task, as in paper Fig. 5. Error-rate metrics are converted to "higher is better" before correlating.)*

## 7. Results
PR wav2vec2-base complete; see `10_final_report.md` §7 (PER per layer, Spearman ρ 0.80 / 0.93). Remaining runs queued.
- 2026-10-30: one SLURP evaluation hit a CUDA OOM at test time while two workers shared the GPU; `run_unattended_3.sh` re-evaluates any run whose `test_result.txt` has no metric.

### Results snapshot, 2 Nov 2026, 22:50 (test set; PR = PER %, ASR = WER % without LM, SLURP = accuracy %)
| Run | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PR wav2vec2 | 42.8 | 39.9 | 33.8 | 29.5 | 22.5 | 15.4 | 11.4 | 9.3 | 8.1 | **7.5** | 10.7 | 31.9 | 34.2 | 6.7 |
| PR HuBERT | 47.4 | 42.1 | 39.1 | 34.8 | 31.0 | 22.6 | 16.7 | 12.2 | 9.4 | 8.1 | **6.7** | 7.1 | 8.5 | 6.2 |
| ASR wav2vec2 | 30.2 | 25.6 | 22.7 | 20.0 | 18.5 | 15.4 | 12.5 | 9.8 | 7.5 | **7.1** | … | … | … | … |
| SLURP-scen. wav2vec2 | 21.7 | 24.1 | 24.6 | 24.6 | 24.6 | (re-eval) | 31.5 | **34.7** | 34.1 | 27.9 | 19.9 | 18.0 | 19.3 | 28.1 |
| SLURP-scen. HuBERT | 19.9 | 21.8 | 24.8 | 27.0 | 30.6 | 36.0 | 42.4 | 50.7 | 56.7 | **57.8** | 56.4 | (re-eval) | (re-eval) | (re-eval) |
| SLURP-action wav2vec2 | (re-eval) | 30.4 | 30.2 | 30.4 | 30.3 | (re-eval) | 33.4 | (re-eval) | (re-eval) | … | … | … | … | … |

Spearman ρ (layers with a score) between CCA and the task score (1 − error or accuracy):
PR wav2vec2 phone 0.80 / word 0.93; PR HuBERT 0.89 / 0.93; ASR wav2vec2 (L0–9) 0.83 / 0.92;
SLURP-scenario wav2vec2 0.66 / 0.80; SLURP-scenario HuBERT (L0–10) 0.87 / 1.00.

* "(re-eval)": training finished but the test pass hit a CUDA OOM while sharing the GPU with ASR training.
  `run_unattended_3.sh` re-evaluates these once both queues are done (GPU free).
* SLURP at 15k steps is under-trained: SLURP-action wav2vec2 predicts "query" for 84–90 % of test items
  (majority-class rate 29.0 %; scenario majority 13.8 %), so its early-layer scores are near chance level.
  SLURP absolute accuracies are far below the paper's; only the layer ranking is used.

## Restart, 8 Nov 2026
The queues were stopped by the user on 4 Nov 13:27. The re-evaluation sweep of batch 3 then started at once
and every test pass failed with CUDA OOM: orphaned data-loader workers of the killed runs (parent PID 1)
still held 18 GB of GPU memory. Those orphans were killed on 8 Nov, and `run_unattended_4.sh` restarted
two queues (ASR; SLURP scenario + action) with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
followed by a re-evaluation sweep. Interrupted runs resume from their last `states-*.ckpt`.
State at restart: PR 28/28, ASR 17/28 (HuBERT layer 3 at step 3000), SLURP-scenario 24/28 (4 need only
the test pass), SLURP-action 9/28 (4 test-only, 8 partial, 5 not started).

## Base models: final results (10 Nov 2026)
All 112 base runs finished (batch 4 ended 10 Nov 01:34). Tables and Spearman ρ are produced by
`downstream/summarize.py` → `downstream/summary/downstream_results.csv`, `downstream/summary/spearman.csv`.
Mean wall time per run (two queues sharing the GPU): PR 1.6 h, ASR 4.3 h, SLURP 1.8–1.9 h.

Spearman ρ over layers 0–12, phone CCA / word CCA vs 100−PER, 100−WER, accuracy:

| Task | wav2vec2-base | HuBERT-base |
|---|---|---|
| PR | 0.80 / 0.93 | 0.89 / 0.93 |
| ASR | 0.69 / 0.83 | 0.92 / 0.90 |
| SLURP-scenario | 0.67 / 0.84 | 0.79 / 1.00 |
| SLURP-action | 0.67 / 0.84 | 0.80 / 1.00 (0.995) |

Best single layer: PR w2v2 L9 7.5 %, HuBERT L10 6.7 %; ASR WER w2v2 L9 7.1 %, HuBERT L10 7.1 %;
SLURP-scenario acc w2v2 L7 34.7 %, HuBERT L9 57.8 %; SLURP-action acc w2v2 L8 35.6 %, HuBERT L9 50.8 %.
Word CCA predicts the layer ranking better than phone CCA for every task and model except HuBERT ASR.

## Large models (started 10 Nov 2026)
- Checkpoints converted with s3prl's converters to `$FAST/models/{wav2vec2_large_lv60,hubert_large_ll60k}.converted.pt`
  (SHA-256 ada77903…d206 and 39ad1091…1353); both load as `wav2vec2_local` / `hubert_local` with 25 hidden
  states of 1024 dims. The fairseq originals are unchanged.
- Layers (`layers_for` in `run_downstream_base.sh`): every 4th layer plus the CCA peak layers plus all layers:
  wav2vec2-large 0 4 8 10 12 15 16 20 24 all; HuBERT-large 0 4 8 12 16 20 21 24 all.
- Same heads, steps and hyper-parameters as the base runs. Driver: `run_unattended_5.sh`
  (Q0 ASR; Q1 PR → SLURP-scenario → SLURP-action). Measured: ASR ≈ 1.7 s/step (≈ 7 h/run), PR ≈ 3.3 s/step (≈ 4.6 h/run).

## Final state (1 Dec 2026, cair server)

Moved to the cair server on 14 Nov (RTX 5070, **12 GB**; CPU locked at 800 MHz; everything through `on_cair.sh`).
All results below are in `downstream/summary/downstream_results.csv` (`summarize.py`), figures in `downstream/summary/plots/`.

### Protocol changes forced by the 12 GB GPU
| Change | Why | Effect on comparability |
|---|---|---|
| wav2vec2-large PR / SLURP: batch ÷ 4, gradient accumulation × 4 (same 32 utterances per step) | memory | none: wav2vec2-large features do not depend on padding (max relative difference 5.5e-6, checked 15 Nov) |
| HuBERT-large SLURP: test at batch 8 (training and dev at 32) | test OOM (4.2 GiB allocation on the longest utterances) | small: HuBERT-large features depend slightly on padding (0.16) |
| Layers above the probed one are removed from the upstream (`_truncate_upstream.py`) | memory and speed | none: the selected hidden state is identical |
| Noise experiment (docs/13): PR batch 4 × 8 for every condition | full fine-tuning at 16 does not fit | the `_rep` clean PERs agree with the batch-16 protocol within 0.5 points (L12 wav2vec2-base: 31.7 vs 34.2) |

**Padding matters for the base models.** The stored wav2vec2-base SLURP-scenario layer-7 checkpoint gives test accuracy
0.347 at test batch 32 (the setting of all base results), 0.392 at batch 8, 0.420 at batch 1. All base results use the
same batch, so the layer ranking is comparable; absolute values depend on it.

### Silent OOM skips (s3prl)
s3prl catches CUDA out-of-memory errors in training, skips the batch and goes on, without advancing the step counter. When
two runs shared the GPU, deep-layer large-model runs skipped thousands of batches (always the longest utterances). Rules
adopted: count `CUDA out of memory` lines in every `train.log`; at most one deep large-model run at a time; a watchdog
stops the second queue on any new skip. Audit of all 151 run logs on 30 Nov (`downstream/audit_runs.sh`):

| Run | Problem | Action | Old → new |
|---|---|---|---|
| SLURP-action HuBERT-large L0 | stopped by the watchdog at step ~2000 and then tested from `states-1750.ckpt` | rerun 15k steps alone | 29.24 → 29.69 % |
| SLURP-scenario wav2vec2-base L0 | 2,516 skipped batches (~14 %) | rerun alone (0 skips) | 21.71 → 21.67 % |
| ASR HuBERT-base L0 | 2,911 skipped batches (~16 %) | rerun alone (0 skips) | 32.78 → 32.23 % WER |
| SLURP-action wav2vec2-large L6 (G2, 23 Nov) | 4,106 skipped batches in two lanes | rerun alone | (superseded result kept in `results_superseded/`) |
| others | ≤ 270 skips (≤ 1.5 %), e.g. ASR HuBERT-base L1 270, PR wav2vec2-large L18 139, HuBERT-large SLURP 21–65 | kept | — |

The reruns changed no layer ranking and no ρ. Superseded results: `downstream/results_superseded*/`,
`results_noise_superseded*/`, run dirs in `puneeth_fastdata/downstream_runs_superseded_1130/`.
Also fixed: wav2vec2-base SLURP-scenario layer 10 had stopped at step 8,000 on 31 Oct (0.199); rerun to 15k: 0.238.

### wav2vec2-large layer 24 and all-layers
Raw runs fail: ASR WER 98.4 % (L24) and 99.6 % (all), PR L24 97.9 %, SLURP L24 at chance. Cause (feature statistics,
16–26 Nov): layers 22–23 have std 1200–2200 and swamp the weighted sum; layer 24 has std 0.26 and is nearly one constant
vector per utterance (frame-to-frame cosine 0.99; the time-varying part is 3–6 % of the std, against 72 % at L12/L20).
CCA still finds phone information there (0.71) because CCA centres every dimension.

| Variant | What | ASR WER | PR PER | SLURP-scen. | SLURP-act. |
|---|---|---|---|---|---|
| raw | — | L24 98.4, all 99.6 | L24 97.9, all 5.16 | L24 9.4, all 35.6 | L24 29.0, all 41.2 |
| `_norm` | per-frame LayerNorm (one layer) / `--upstream_feature_normalize` (all) | L24 99.99, **all 4.50** | L24 90.9 | L24 10.3, **all 59.1** | L24 29.0, **all 53.1** |
| `_cmvn` | per-utterance mean/variance normalisation per dimension (L24) | **L24 9.84** | **L24 18.1** | L24 5.8 | — |

CMVN removes the constant per-utterance vector and lets the probe see the small time-varying part: it fixes the frame-level
tasks but not SLURP, where mean pooling of a mean-removed sequence is about zero.

### Final tables (test; PR = PER %, ASR = WER %, SLURP = accuracy %; best single layer in bold)
| Task | Model | Layers (score) | all |
|---|---|---|---|
| PR | wav2vec2-base | 0 42.8, 4 22.5, 8 8.1, **9 7.5**, 10 10.7, 11 31.9, 12 34.2 | 6.7 |
| PR | HuBERT-base | 0 47.4, 4 31.0, 8 9.4, **10 6.7**, 11 7.1, 12 8.5 | 6.2 |
| PR | wav2vec2-large | 0 51.5, 8 17.4, 10 18.0, 12 18.4, 14 12.9, 15 10.4, **16 8.65**, 18 9.5, 20 13.6, 24 97.9 (cmvn 18.1) | 5.2 |
| PR | HuBERT-large | 0 63.3, 8 30.2, 12 15.6, 16 11.6, 20 12.4, 21 8.5, **24 4.87** | 4.4 |
| ASR | wav2vec2-base | 0 30.2, 4 18.5, 8 7.5, **9 7.1**, 10 8.8, 12 15.7 | 7.7 |
| ASR | HuBERT-base | 0 32.2, 4 20.3, 8 11.3, **10 7.06**, 11 7.5, 12 8.7 | 7.6 |
| ASR | wav2vec2-large | 0 33.6, 8 14.1, 12 6.5, 14 4.87, **15 4.66**, 16 4.71, 18 5.1, 20 6.1, 24 98.4 (cmvn 9.84) | 99.6 (norm 4.50) |
| ASR | HuBERT-large | 0 36.9, 8 21.0, 12 14.2, 16 7.7, 20 4.9, **21 4.13**, 24 4.8 | 4.3 |
| SLURP-scen. | wav2vec2-base | 0 21.7, 4 24.6, **7 34.7**, 8 34.1, 10 23.8, 12 19.3 (50k steps: best L8 41.5) | 28.1 |
| SLURP-scen. | HuBERT-base | 0 19.9, 4 30.6, 8 56.7, **9 57.8**, 12 48.3 | 53.4 |
| SLURP-scen. | wav2vec2-large | 0 21.8, 8 53.2, 10 60.8, **12 63.8**, 16 57.4, 20 48.0, 24 9.4 | 35.6 (norm 59.1) |
| SLURP-scen. | HuBERT-large | 0 19.1, 12 51.1, 16 63.8, **20 66.7**, 21 65.8, 24 57.9 | 65.1 |
| SLURP-act. | wav2vec2-base | 0 29.7, **8 35.6**, 12 29.3 | 32.0 |
| SLURP-act. | HuBERT-base | 0 29.4, 8 49.5, **9 50.8**, 12 42.9 | 46.7 |
| SLURP-act. | wav2vec2-large | 0 29.9, 8 50.5, **12 59.8**, 16 55.5, 20 46.4, 24 29.0 | 41.2 (norm 53.1) |
| SLURP-act. | HuBERT-large | 0 29.7, 12 46.9, 16 60.9, **20 64.2**, 24 51.1 | 61.4 |

Spearman ρ and the paper comparison: docs/12. Noise: docs/11 and docs/13.
