# 13 — Noise: analysis of the existing results, and layer-wise fine-tuning under noise (base models)

Written 28–29 Nov 2026 on the cair server. Deadline for all results: 2 Dec 2026.

## 1. Question

The noise results (docs/11, `downstream/summary/noise/`) show that AWGN lowers every layer's CCA and task score, more
for the upper layers and at low SNR, and that the best layer under noise is sometimes a different one. Two follow-up
questions, for the base models only:

1. How much of the loss under noise is the probe (trained on clean audio only) and how much is the representation?
2. Does fine-tuning the layers below the probed layer under noise recover the performance, and does it change
   which layer is best at each SNR? In particular: can a layer that is not the best one on clean audio become the
   best (or reach the clean-best layer's score) once its lower layers are adapted to noise?

## 2. Design

| Item | Choice | Why |
|---|---|---|
| Models | wav2vec2-base, HuBERT-base | small models only (request of 28 Nov); 12 layers |
| Task | PR (phone error rate), LibriSpeech train-clean-100 / dev-clean / test-clean | the cheapest task (5k steps) and the one most directly tied to phone CCA; ASR/SLURP do not fit the deadline |
| Layers | 4, 6, 8, 10, 12 | spans the phone-CCA peak (L9 / L11) and the low and top layers |
| Test | clean and AWGN 20 / 10 / 5 / 0 dB (same noise as docs/11 and `run_noise_eval.sh`) | |
| Batch | 4 utterances × 8 accumulation = 32 per step, for every condition | full fine-tuning at batch 16 does not fit in 12 GB (pilot 28 Nov: 11.3 GB, continual OOM skips); same batch in all conditions keeps them comparable (base models depend on padding, so absolute PER differs slightly from the batch-16 protocol runs) |

Conditions (`VARIANT` in `downstream/run_downstream_base.sh`, result dirs `layer_<n><variant>`):

| Name | Upstream | Training audio | Answers |
|---|---|---|---|
| `_rep` | frozen | clean | baseline (the original base-model checkpoints are on the old server, so the clean probes are retrained) |
| `_mc` | frozen | each utterance clean or 20/10/5/0 dB, uniformly | question 1: what a noise-aware probe alone recovers |
| `_ftmc` | transformer layers below the probe fine-tuned (lr 5e-5; probe lr 1e-2; CNN frozen; layers above the probe removed) | as `_mc` | question 2 |

`_mc` vs `_rep` isolates the probe; `_ftmc` vs `_mc` isolates the adaptation of the representation.
30 runs; dev selection on clean dev-clean (as in the protocol). Measures per model and SNR: PER per layer; best layer;
retention (noisy / clean score); gain of `_mc` and `_ftmc` over `_rep`; whether the layer ranking of `_ftmc` under
noise still follows clean CCA.

Code (28 Nov; opt-in, off by default):
- `s3prl/downstream/runner.py`: `S3PRL_TRAIN_AWGN_SNRS` (training-time noise, drawn per utterance, fixed by seed/step);
  `S3PRL_UPSTREAM_LR` (own learning rate for a trainable upstream). Backup: session scratchpad `runner.py.bak_1128`.
- `s3prl/downstream/_truncate_upstream.py`: `S3PRL_TRUNCATE_TRAINABLE=1` also truncates a trainable upstream (must be
  set at training and test; `run_downstream_base.sh` and `run_noise_eval.sh` do this for `_ftmc`).
- The experts already set `layerdrop = 0` and `feature_grad_mult = 0` (CNN frozen).
- Pilot (wav2vec2-base L12, `_ftmc`, 150 steps): 1.55 s/step, 8.0 GB, no OOM; test PER 0.111 clean, 0.187 at 5 dB
  (the frozen clean probe of the protocol: 0.342 clean after 5000 steps).

Schedule (`run_cair_noise_ft.sh`, started Sat 28 Nov 23:36): phase 1 `_rep` and `_mc` in two lanes (frozen, light),
phase 2 `_ftmc` alone (≈ 1–2.2 h each), deepest layers first and models alternating so that partial results stay
balanced; noise tests after each run; no new run after Tue 1 Dec 20:00; analysis `downstream/noise_ft_analysis.py`.
Finished Mon 30 Nov 15:42 (all 30 runs, 0 OOM skips; every run reached 5000 steps; all noise tests present).

## 2b. Results (30 Nov; `downstream/summary/noise_ft/`, console output `analysis_output.txt`)

PER % at clean / 20 / 10 / 5 / 0 dB (test-clean; PER can exceed 100 % through insertions):

| Model | Layer | `_rep` (frozen, clean probe) | `_mc` (frozen, noise probe) | `_ftmc` (fine-tuned below L) |
|---|---|---|---|---|
| wav2vec2-base | 4 | 22.5 / 33.3 / 60.2 / 75.4 / 86.1 | 24.8 / 31.2 / 48.2 / 62.2 / 76.4 | 12.4 / 14.4 / 19.7 / 26.5 / 38.0 |
| | 6 | 11.1 / 15.9 / 39.3 / 61.9 / 83.6 | 13.6 / 16.9 / 34.0 / 52.0 / 71.6 | 6.1 / 7.1 / 10.4 / 15.4 / 25.9 |
| | 8 | **7.9** / **10.6** / **28.4** / **53.1** / **81.3** | 10.0 / 12.0 / 26.4 / 48.8 / 76.4 | 3.2 / 3.8 / 5.6 / 8.9 / 17.2 |
| | 10 | 9.9 / 12.6 / 34.7 / 62.3 / 87.3 | 12.8 / 12.3 / **22.8** / **43.7** / **69.9** | **2.3** / 2.6 / 3.9 / 6.3 / 13.0 |
| | 12 | 31.7 / 58.3 / 120.8 / 142.9 / 127.9 | 45.5 / 39.5 / 45.0 / 62.1 / 83.5 | 2.3 / **2.6** / **3.8** / **6.1** / **12.8** |
| HuBERT-base | 4 | 30.4 / 39.2 / 59.6 / 72.3 / 82.6 | 34.3 / 38.6 / 49.5 / 59.5 / 71.7 | 17.1 / 19.2 / 25.3 / 32.3 / 43.7 |
| | 6 | 16.4 / 21.2 / 40.8 / 61.1 / 82.4 | 18.8 / 22.2 / 35.8 / 51.3 / 70.6 | 9.8 / 11.2 / 15.4 / 21.3 / 32.4 |
| | 8 | 9.2 / 11.8 / 24.6 / 43.7 / 69.4 | 11.2 / 13.0 / 22.5 / 37.7 / 59.6 | 5.2 / 5.9 / 8.5 / 12.8 / 22.3 |
| | 10 | **6.7** / **8.3** / **17.6** / **35.2** / **63.6** | **8.1** / **9.1** / **15.6** / 30.5 / 58.2 | 2.8 / 3.1 / 4.6 / 7.2 / 14.7 |
| | 12 | 8.7 / 10.8 / 22.5 / 41.9 / 70.5 | 10.2 / 10.7 / 16.5 / **29.3** / **54.6** | **2.3** / **2.5** / **3.5** / **5.6** / **11.6** |

Bold = best layer of that condition and SNR. The `_rep` clean PERs agree with the batch-16 protocol runs within 0.5
points except wav2vec2-base L12 (31.7 vs 34.2), so the batch change does not alter the clean layer picture.

Findings:
1. **The loss under noise is mostly in the representation, not the probe.** A noise-trained probe on the frozen model
   (`_mc`) gains 2–12 points at 10–0 dB over the clean probe (best layer at 0 dB: 81.3 → 69.9 wav2vec2-base, 63.6 → 54.6
   HuBERT-base) and loses about 2 points on clean audio.
2. **Fine-tuning the layers below the probe under noise recovers almost all of it.** Best layer at 10 dB: 3.8 / 3.5 %
   (frozen 28.4 / 17.6); at 0 dB: 12.8 / 11.6 % (frozen 81.3 / 63.6). Fine-tuned models are also better on clean audio
   (2.3 % vs 7.9 / 6.7), because the probe is no longer limited by a frozen representation.
3. **The best layer changes.** Frozen: wav2vec2-base L8 and HuBERT-base L10 at every SNR. Noise probe: one layer higher
   at low SNR (L10, L12). Fine-tuned: the top layer L12 is best at every noisy SNR for both models (wav2vec2-base clean:
   L10 2.32 vs L12 2.33, a tie). wav2vec2-base L12 goes from the worst frozen layer (128 % at 0 dB) to the best. So
   **yes: with fine-tuning under noise, a layer that is poor in the frozen analysis becomes the best one**, and the
   ranking becomes "deeper is better" (more trainable layers below the probe).
4. **Clean CCA no longer ranks the fine-tuned layers for wav2vec2-base** (Spearman over 5 layers about 0, against 0.3–0.9
   frozen); for HuBERT-base it stays 1.0 because its CCA already increases to L11. The frozen-layer CCA describes the
   pretrained representation, not what a layer can become after adaptation.
5. Oddity, checked (not a failure): wav2vec2-base L12 `_mc` is worse clean (45.5) than at 20 dB (39.5). Its dev PER was
   0.46–0.52 at every evaluation, so the run trained normally; L12 of wav2vec2-base is a poor, unstable layer for PR.

Caveat for finding 3: after fine-tuning, depth L means L adaptable layers, so the deeper layer has more capacity; the
result says what is reachable at depth L under noise, not that the pretrained layer L contains more noise-robust
information.

## 2c. Result audit, 30 Nov (`downstream/audit_runs.sh`, `downstream/audit_noise.sh`; reruns `run_cair_fix_1130.sh`)

All run logs on the cair server were checked for steps reached, OOM-skipped batches, NaN, the checkpoint that was tested,
and complete noise tests. Findings and actions:

| Run | Problem | Action |
|---|---|---|
| SLURP-action HuBERT-large L0 | stopped by the slot-2 OOM watchdog at step ~2000 (22 Nov) and then tested from `states-1750.ckpt`; 0.292 was counted as a 15k result | rerun (15k, alone) |
| SLURP-scenario wav2vec2-base L0 | 2,516 OOM-skipped batches (~14 %, the longest utterances) | rerun alone |
| ASR HuBERT-base L0 | 2,911 OOM-skipped batches (~16 %) | rerun alone |
| ASR HuBERT-base L1 (270 skips, 1.5 %), PR wav2vec2-large L18 (139), HuBERT-large SLURP (21–65 each) | small | kept, stated |
| PR wav2vec2-large L10/L12 worse than L8; PR HuBERT-large L20 worse than L16 | matches dips in the phone CCA (0.74/0.72 vs 0.77; 0.77 at L20) | genuine, kept |
| wav2vec2-large L24 / all (raw) | known feature-scale failure | already fixed by `_norm` / `_cmvn` reruns |
| wav2vec2-base SLURP (all layers low) | under-training (gap G3) | partly addressed by the 50k-step G3 runs; stated |

Old dirs and results moved to `*_superseded_1130`. Reruns, their noise tests and all summaries: `run_cair_fix_1130.sh`
(started Mon 30 15:42; no new run after Tue 1 Dec 14:00).

## 2d. Controls (1–2 Dec; `run_cair_ft_control.sh`, results in `downstream/summary/noise_ft/controls.csv`)

| Name | What | Layers | Answers |
|---|---|---|---|
| `_ftc` | as `_ftmc` but trained on clean audio only | 12, 8 (both models) | is the noisy-test gain of `_ftmc` due to fine-tuning itself or to training under noise? |
| `_ftmc_s2` | `_ftmc` with seed 2 (probe init, data order and training noise) | 12 (both models) | seed variation of the main result |

Test noise is the same for every run (seed 1337, `S3PRL_EVAL_AWGN_SEED`; before 1 Dec the test noise used the run's
seed, which was 1337 for every run, so earlier results are unchanged). Code: `run_downstream_base.sh` variants `_ftc`,
`_ftmc_s2` (`--seed 2`); `run_noise_eval.sh` truncates the upstream for all three fine-tuned variants. Backups `*.bak_1201`.

Results (finished Wed 2 Dec 10:40, 6 runs, 0 OOM skips; PER % clean / 20 / 10 / 5 / 0 dB):

| Model | Layer | frozen, clean probe | fine-tuned, clean audio (`_ftc`) | fine-tuned under noise (`_ftmc`) | `_ftmc` seed 2 |
|---|---|---|---|---|---|
| wav2vec2-base | 8 | 7.9 / 10.6 / 28.4 / 53.1 / 81.3 | 3.2 / 4.9 / 20.4 / 49.1 / 82.3 | 3.2 / 3.8 / 5.6 / 8.9 / 17.2 | — |
| wav2vec2-base | 12 | 31.7 / 58.3 / 120.8 / 142.9 / 127.9 | 2.3 / 3.4 / 15.9 / 43.0 / 75.1 | 2.3 / 2.6 / 3.8 / 6.1 / 12.8 | 2.3 / 2.5 / 3.8 / 6.0 / 12.6 |
| HuBERT-base | 8 | 9.2 / 11.8 / 24.6 / 43.7 / 69.4 | 5.0 / 6.9 / 17.2 / 35.6 / 64.5 | 5.2 / 5.9 / 8.5 / 12.8 / 22.3 | — |
| HuBERT-base | 12 | 8.7 / 10.8 / 22.5 / 41.9 / 70.5 | 2.3 / 3.0 / 9.0 / 25.1 / 58.9 | 2.3 / 2.5 / 3.5 / 5.6 / 11.6 | 2.3 / 2.5 / 3.6 / 5.6 / 11.7 |

- **The noisy-test gain comes from training under noise, not from fine-tuning itself.** Clean fine-tuning reaches the
  same clean PER as `_ftmc` (2.3 % at L12), but under noise it stays close to the frozen model at 5–0 dB (L12 0 dB:
  75.1 / 58.9 % vs 12.8 / 11.6 %). It helps somewhat at 20–10 dB.
- **Seed variation is small:** seed 2 is within 0.2 points of seed 1337 at every SNR for both models.
- So finding 3 of §2b holds: the top layer becomes the best under noise because its lower layers were adapted to noise.

## 3. Limitations (to state in the report)

- One task (PR) and five layers per model; no ASR/SLURP, no large models.
- One seed per run.
- Fine-tuning changes all layers below the probe, so "layer L after fine-tuning" is a different network for each L;
  the comparison is "best achievable at depth L", not the same representation.
- Training noise uses the same AWGN family as the test (matched condition); robustness to other noise types is not
  tested.
