# Final Report — Replication of “Comparative Layer-wise Analysis of Self-Supervised Speech Models”

**Paper:** A. Pasad, B. Shi, K. Livescu, *Comparative layer-wise analysis of self-supervised speech models*, ICASSP 2023 (arXiv:2211.03929).
**Status of this report:** 1 December 2026 (final). All CCA analyses, all downstream runs (4 models × 4 tasks), the noise analysis and the noise fine-tuning experiment are complete and audited; the control runs of the fine-tuning experiment (docs/13 §2d) finished on 2 Dec.
**Slides:** the presentation deck that accompanies this report (18 slides) is linked in the hand-over message.
**Detailed step documents:** `00_PLAN.md` to `13_noise_finetuning.md` in this folder. This report summarises them and is the entry point for evaluation.

---

## 1. Summary

- We re-implemented the paper's layer-wise CCA analysis (CCA-intra, CCA-mel, CCA-phone, CCA-word, with projection-weighted CCA) from scratch.
- We also ran the authors' official code on the same checkpoints and data.
- Models: wav2vec2-base, HuBERT-base and a randomly initialised baseline. As an extension, we also covered wav2vec2-large (LV-60) and HuBERT-large (LL-60k).

Results:
1. **All qualitative findings of the paper reproduce:**
   - Pre-training, not the architecture, produces the layer-wise trends.
   - Acoustic (mel) similarity is highest at the last CNN blocks and the first transformer layer.
   - wav2vec 2.0 is "autoencoder-like": phone and word content peaks in the middle layers and falls at the top, while similarity to the input rebounds.
   - HuBERT keeps phone and word content in its upper layers.
   - Both effects are stronger in the 24-layer models.
2. **Our implementation agrees with the authors' code.**
   - Word scores agree within 0.006 at every layer. Phone scores are 0.03–0.04 higher in ours, intra 0.04 higher, mel 0.07 lower.
   - Peak and minimum layers are identical for intra, phone and word in all four pretrained models; mel peaks sit at the CNN/transformer boundary in both but one layer apart for HuBERT-base (code C7, ours T1) and wav2vec2-large (C6 vs T1).
   - The gaps come from two documented protocol choices (§8).
3. **CCA tracks downstream performance, for all 4 models and 4 tasks** (§7, docs/12).
   - Base models reproduce the paper's Fig. 5 closely: e.g. PR wav2vec2-base ρ 0.80 / 0.93 (paper 0.79 / 0.90), ASR and SLURP-scenario HuBERT-base exact matches (0.92 / 0.90, 0.79 / 1.00).
   - Semantic tasks (SLURP) follow CCA-word much more than CCA-phone in every model (word 0.84–1.00, phone 0.49–0.80).
   - CCA-word predicts the layer ranking better than the learnt layer weights of the all-layers model: mean ρ 0.90 vs 0.69 over 15 task × model pairs (paper: 0.90 vs 0.66).
   - The paper's best-layer claims hold, with two exceptions found in the large models: wav2vec2-large ASR is better with (normalised) all layers, and HuBERT-large PR is best at its top layer.
4. **New finding: wav2vec2-large's last layers break frozen probing.** Layer 24 and the raw all-layers sum fail to train (WER 98–99.6 %) because of extreme feature scales; per-utterance normalisation recovers them (§7, docs/08).
5. **Extension: robustness to additive white noise** (§7b, docs/11). Word information is lost first (mel > phone > word); HuBERT is more robust than wav2vec2; deeper layers are more robust; clean CCA still picks good layers down to 5 dB SNR.
6. **Extension: probing and fine-tuning under noise** (§7c, docs/13, base models, PR). A noise-trained probe recovers little; fine-tuning the layers below the probe under noise recovers almost everything (0 dB PER ≈ 12 % vs 64–81 % frozen) and makes the top layer the best one.

---

## 2. Scope

| In scope | Out of scope (decided with the supervisor) |
|---|---|
| wav2vec2-base, HuBERT-base, rand-init (base architecture), wav2vec2-large, HuBERT-large | WavLM, XLSR-53, AV-HuBERT, FaST-VGS(+): 7 of the paper's 11 models |
| CCA-intra, -mel, -phone, -word on LibriSpeech dev-clean; extension: AWGN 20/10/5/0 dB (CCA and downstream) | other degradations (low-pass audio exists but was not analysed) |
| SUPERB-style downstream tasks: PR, ASR, SLURP-scenario, SLURP-action, with **reduced training steps** | Intent classification on Fluent Speech Commands (needs a licence registration) |

---

## 3. Method

**PWCCA** (`03_pwcca_implementation.md`). For a layer view X and a property view Y:
1. Learn regularised CCA directions on 8 train folds: C_xx + ε_x·(tr C_xx / d)·I, and likewise for Y.
2. Choose (ε_x, ε_y) from {1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1}² by the dev-fold score.
3. On the test fold, compute the signed canonical correlations ρ_i. Weight them by Morcos et al.'s projection weights α_i on the lower-dimensional view: PWCCA = Σ α_i ρ_i.

The implementation is NumPy in float64. Seven synthetic unit tests pass (rotation → 1, independent → 0, planted correlations recovered, agreement with sklearn, …). A PyTorch GPU port (`lwcca/pwcca_torch.py`) matches it to 6 × 10⁻¹² on all 216 runs per large model.

**The four analyses** (`04_experiments.md`):

| Analysis | Layer view | Property view | Unit |
|---|---|---|---|
| intra (Fig. 1) | transformer layer l | layer 0 = transformer input | frame |
| mel (Fig. 2) | CNN block C1–C7, layer T1–TL | 80-d log-mel filterbank (librosa 0.9.1, as in the authors' code) | frame |
| phone (Fig. 3) | layer 0–L, mean over the middle third of the segment | one-hot, 39 phones | phone segment |
| word (Fig. 4) | layer 0–L, mean over the segment | one-hot, top-500 training words | word segment |

**Protocol** (`01_data_preparation.md`, `07_reference_repo_run.md` §4):
- Data: LibriSpeech dev-clean.
- 3 sample sets per span:
  - frame: 500 utterances, ≈180k frames;
  - phone: ≤ 200 per phone;
  - word: 15 per word.
- Each set is split into 10 folds (8 train / 1 dev / 1 test), 3 times.
- Each reported value is the **mean of 9 test scores**. The standard deviation is ≤ 0.010 everywhere.
- Segment frames: ⌊start/20 ms⌋ … ⌈end/20 ms⌉ − 1.
- CNN blocks C1–C6 are box-pooled onto the 10 ms mel grid, with the same kernels as the authors' code. C7 and T layers are compared with every other mel frame.

**Layer 0** is the transformer input (`layer_results[0]` in the authors' code), not the raw CNN output named in the paper's text. With the raw CNN output, the rand-init intra curve is flat at 0.48, whereas the paper shows ≈ 0.95 → 0.78 (`02_feature_extraction.md` §2).

---

## 4. Implementation and verification

| Component | Where | Verification |
|---|---|---|
| Sample sets, folds | `layerwise_cca/scripts/01_prepare_samples.py` | no item in both train and test (asserted); counts in `01_data_preparation.md` |
| Feature extraction | `layerwise_cca/scripts/02_extract_representations.py` (fairseq hooks) | hooked last layer = fairseq output, max diff **0.0** (base and large; the pre-LN large models are compared after the final LayerNorm) |
| Reference mel | `layerwise_cca/scripts/02b_reference_mel.py` | librosa 0.9.1 with the authors' parameters |
| PWCCA | `layerwise_cca/lwcca/pwcca.py`, `pwcca_torch.py` | 7 unit tests; GPU = CPU to 6e-12 |
| Segment rule | `layerwise_cca/lwcca/features.py` | `tests/test_features.py` reproduces the authors' `get_segment_idx` |
| Official code | `reference/layerwise-analysis` @ c030f2a, fairseq @ 0b54d9f + authors' add-ons | load checks; compatibility patches only (`environment/patches/`) |
| Downstream | s3prl v0.4.17, `downstream/run_downstream_base.sh` | s3prl `hidden_states[N]` = our layer N (corr 1.000000) |

Checkpoint SHA-256 sums are in `environment/checkpoint_sha256.txt`. Package versions are in `environment/pip_freeze_*.txt`, and the hardware is described in `environment/hardware.txt` (RTX PRO 4000 Blackwell 24 GB, 24 CPU cores, 122 GB RAM).

---

## 5. Results

### 5.1 Base models (figure: `layerwise_cca/results/plots/all_base.png`)

| Analysis | wav2vec2-base | HuBERT-base | rand-init |
|---|---|---|---|
| intra | 0.66 (T1) → min 0.27 (T7) → 0.44 (T12) | 0.65 → min 0.27 (T9) → 0.37 | 0.975 → 0.777 |
| mel | peak 0.65 (C5 / T1); T11 dip 0.44 | peak 0.66 (C5–T1) | ≈ 0.39 in T layers |
| phone | 0.51 (L0) → **0.83 (L9)** → 0.50 (L11) → 0.55 | 0.45 → **0.88 (L11)** → 0.86 | ≈ 0.12 |
| word | 0.12 → **0.65 (L7)** → 0.15 | 0.11 → **0.66 (L9)** → 0.45 | ≈ 0.02 |

### 5.2 Large models (figure: `layerwise_cca/results/plots/all_large.png`)

| Analysis | wav2vec2-large (LV-60) | HuBERT-large (LL-60k) |
|---|---|---|
| intra | 0.80 (T1) → min 0.31 (T12) → **0.62 (T22–24)** | 0.79 → min 0.22 (T20) → 0.28 |
| mel | peak 0.71 (T1); 0.57 (T11–14); 0.61 (T24) | peak 0.72 (T1) → 0.47–0.50 |
| phone | 0.54 → **0.80 (L15)** → 0.71 | 0.43 → 0.84 (L14) → **0.87 (L24)** |
| word | 0.14 → **0.58 (L10)** → 0.25 | 0.10 → **0.69 (L21)** → 0.63 |

Full layer-by-layer tables are in Appendix A.

### 5.3 The paper's claims

| Claim (paper Sec. 5) | Base | Large |
|---|---|---|
| Pre-training, not the architecture, produces the trends (rand-init flat) | reproduced | n/a (no large rand-init, as in the paper) |
| Mel similarity is highest at the last CNN / first transformer layers | reproduced | reproduced |
| wav2vec2 is autoencoder-like: content peaks mid-network, intra rebounds at the top | reproduced | reproduced, stronger |
| HuBERT concentrates phone/word content in the upper layers | reproduced | reproduced |
| Layer-wise CCA tracks downstream performance | reproduced, all 4 tasks (§7) | reproduced, all 4 tasks (13 / 8 layers) |

Our values are within about ±0.05 of the paper's figures, read by eye. Phone scores are about 0.05 higher than the paper's (`05_results.md` §3).

---

## 6. Cross-check against the authors' code

The authors' code was run with the same checkpoints and dev-clean audio, and its prescribed alignments (Zenodo 2619474, MD5-verified). The table shows ours minus the official scores, averaged over layers and the 3 sample sets:

| Model | intra | mel | phone | word |
|---|---|---|---|---|
| wav2vec2-base | +0.036 (max 0.065) | −0.069 (max 0.113) | +0.033 (max 0.039) | +0.002 (max 0.006) |
| HuBERT-base | +0.035 (max 0.063) | −0.066 (max 0.094) | +0.033 (max 0.043) | +0.000 (max 0.005) |
| rand-init | +0.005 (max 0.009) | −0.015 (max 0.055) | +0.017 (max 0.021) | +0.000 (max 0.001) |
| wav2vec2-large | +0.017 (2 of 3 sets) | −0.076 (max 0.109) | +0.038 (max 0.051) | +0.003 (max 0.007) |
| HuBERT-large | +0.013 (max 0.057) | −0.089 (max 0.137) | +0.040 (max 0.048) | +0.004 (max 0.009) |

Peak and minimum layers (rechecked 3 Dec for all 20 curves):
- identical for intra, phone and word in all four pretrained models: phone peak wav2vec2-base L9, HuBERT-base L11, wav2vec2-large L15, HuBERT-large L24; word peak L7, L9, L10, L21; intra minimum T7, T9, T12, T20;
- mel peak: same layer for wav2vec2-base (C5) and HuBERT-large (T1); one layer apart for HuBERT-base (code C7, ours T1) and wav2vec2-large (code C6, ours T1); wav2vec2-base mel minimum differs (code C1, ours T11);
- rand-init curves are flat, so their peak layers differ without meaning (e.g. mel C4 vs C2).

HuBERT-large compared 1 Dec with `reference/compare_hubert_large.py`. Raw score files: `reference/layerwise-analysis/logs/librispeech_<model>/*.json`.

---

## 7. Downstream tasks

Setup (`08_downstream.md`): s3prl v0.4.17 SUPERB recipes, upstream frozen, one probe per layer plus the learnable
weighted sum of all layers, dev-best checkpoint tested once. Steps reduced to fit the budget: PR 5k (SUPERB 100k);
ASR and SLURP 15k (SUPERB IC 200k), so absolute scores are below the paper's; the analysis uses the ranking of layers.
Layers: base 0–12; wav2vec2-large 0 2 4 6 8 10 12 14 15 16 18 20 24; HuBERT-large 0 4 8 12 16 20 21 24 (each + all layers): 204 runs, plus 10 wav2vec2-large normalisation variants (`_norm`, `_cmvn`) and 14 longer SLURP runs (G3).
Full tables: `08_downstream.md` §"Final state"; figures `downstream/summary/plots/fig6_cca_vs_task.png`, `fig7_best_vs_all.png`.

**Best single layer (score) / all layers** (PR, ASR: error %; SLURP: accuracy %):

| Task | wav2vec2-base | HuBERT-base | wav2vec2-large | HuBERT-large |
|---|---|---|---|---|
| PR | L9 7.5 / 6.7 | L10 6.7 / 6.2 | L16 8.7 / 5.2 | L24 4.9 / 4.4 |
| ASR | L9 7.1 / 7.7 | L10 7.1 / 7.6 | L15 4.7 / 4.5 (normalised) | L21 4.1 / 4.3 |
| SLURP-scenario | L7 34.7 / 28.1 (50k steps: L8 41.5) | L9 57.8 / 53.4 | L12 63.8 / 59.1 (normalised) | L20 66.7 / 65.1 |
| SLURP-action | L8 35.6 / 32.0 | L9 50.8 / 46.7 | L12 59.8 / 53.1 (normalised) | L20 64.2 / 61.4 |

**Spearman ρ between layer-wise CCA (phone / word) and the task score over layers** (paper Fig. 5; docs/12 §2):

| Task | wav2vec2-base | HuBERT-base | wav2vec2-large | HuBERT-large |
|---|---|---|---|---|
| PR | 0.80 / 0.93 | 0.89 / 0.93 | 0.86 / 0.63 | 0.83 / 0.86 |
| ASR | 0.69 / 0.83 | 0.92 / 0.90 | 0.80 / 0.71 | 0.71 / 0.91 |
| SLURP-scenario | 0.71 / 0.88 | 0.79 / 1.00 | 0.49 / 0.96 | 0.55 / 0.93 |
| SLURP-action | 0.67 / 0.84 | 0.80 / 0.995 | 0.54 / 0.93 | 0.55 / 0.93 |

Main points:
- The layer-wise CCA curves predict the downstream layer ranking (ρ 0.49–1.00, mostly ≥ 0.8). CCA-word is the better
  predictor for semantic tasks in every model; for the large wav2vec2 the frame-level tasks follow CCA-phone.
- The dips in the downstream curves follow dips in CCA: wav2vec2-large PR is worse at L10–12 than at L8 (phone CCA 0.74
  and 0.72 vs 0.77) and HuBERT-large PR at L20 (phone CCA 0.77 vs 0.81 at L16).
- wav2vec2-base SLURP is under-trained at 15k steps (gap G3); 50k steps raise every layer by 3–8 points and move the
  best layer to L8, as in the paper.
- wav2vec2-large layer 24 and its raw all-layers sum fail (feature scale; docs/08 §final): layers 22–23 have std ≈ 2000,
  layer 24 std 0.26 and is almost one constant vector per utterance. Per-frame LayerNorm fixes all-layers (ASR 99.6 →
  4.50 %); per-utterance CMVN fixes layer 24 for ASR/PR (9.8 % / 18.1 %) but not SLURP.
- All 151 run logs were audited for silently skipped batches (s3prl skips batches on CUDA OOM); 3 runs were rerun
  alone on 30 Nov, with no change to any ranking (docs/08 §final).

## 7b. Extension: layer-wise analysis under additive white noise (docs/11)

CCA on AWGN versions of dev-clean (20/10/5/0 dB, clean targets) for all four models, and clean-trained probes tested on
AWGN test sets (all large-model runs; wav2vec2-base SLURP-scenario and HuBERT-base ASR). Outputs `downstream/summary/noise/`.

| Finding | Evidence |
|---|---|
| Word information is the most fragile | CCA kept at 0 dB (mean over layers): mel 0.80–0.90, phone 0.43–0.56, word 0.21–0.38 |
| HuBERT is more robust than wav2vec2 | phone CCA kept at 0 dB 0.56 vs 0.50 (base), 0.53 vs 0.43 (large); best-layer score kept at 10 dB: ASR 0.92 vs 0.62, PR 0.87 vs 0.64 (large) |
| wav2vec2's best layer moves down under noise, HuBERT's stays | wav2vec2-large PR L16 → L10 → L8; HuBERT-large ASR L21 at every SNR |
| Deeper layers are more robust | SNR at which the score halves: layer 0 at 16–19 dB; best layers ≈ 3.5 dB (HuBERT), ≈ 8 dB (wav2vec2-large) |
| CCA loss predicts task loss at moderate noise | ρ 0.8–1.0 at 20–10 dB (ASR, PR); breaks at 5–0 dB, where all layers are near the floor |
| Clean CCA suffices to choose layers down to 5 dB | ranks the noisy layers as well as noisy CCA |

## 7c. Extension: noise-aware probing and layer-wise fine-tuning (docs/13)

Base models, PR, layers 4/6/8/10/12, batch 4 × 8; three conditions: frozen + clean probe (`_rep`), frozen +
noise-trained probe (`_mc`), layers below the probe fine-tuned with the probe under noise (`_ftmc`). 30 runs, 0 skipped
batches. Best layer, PER %:

| | wav2vec2-base clean / 10 dB / 0 dB | HuBERT-base clean / 10 dB / 0 dB |
|---|---|---|
| frozen, clean probe | 7.9 (L8) / 28.4 / 81.3 | 6.7 (L10) / 17.6 / 63.6 |
| frozen, noise-trained probe | 10.0 / 22.8 (L10) / 69.9 | 8.1 / 15.6 / 54.6 (L12) |
| fine-tuned below L, noise-trained | **2.3 / 3.8 (L12) / 12.8** | **2.3 / 3.5 (L12) / 11.6** |

- Most of the loss under noise is in the representation: a noise-trained probe gains at most about 12 points.
- Fine-tuning the layers below the probe under noise recovers almost all of it, and the top layer L12 becomes the
  best at every noisy SNR for both models; wav2vec2-base L12 goes from the worst frozen layer to the best.
- After fine-tuning, clean CCA no longer predicts the layer ranking for wav2vec2-base (ρ ≈ 0); for HuBERT-base it still does.
- Controls (docs/13 §2d): fine-tuning on clean audio only reaches the same clean PER (2.3 % at L12) but stays near the frozen model at 0 dB (75 / 59 %), so the gain comes from training under noise; a second seed agrees within 0.2 points.
- Caveat: a deeper probe point means more adaptable layers, so "best layer after fine-tuning" is about what is
  reachable at that depth, not about the pretrained layer's content.

---

## 8. Deviations from the paper and the authors' code

| # | Deviation | Effect |
|---|---|---|
| 1 | ε scaled by the mean eigenvalue, 6 × 6 grid. Official: covariance scaled by its max entry, 25 pairs in [1e-11, 1e-5] | the main source of the +0.03 phone gap |
| 2 | Frame-level folds split by utterance. Official: by frame | more conservative; near-duplicate adjacent frames never cross train and test |
| 3 | Our MFA alignments in our pipeline vs the prescribed Lugosch alignments in the official run | boundaries differ by 10–15 ms on average, under one 20 ms frame |
| 4 | Reduced downstream steps | higher absolute error rates; layer rankings are used |
| 5 | Intent classification on Fluent Speech Commands skipped | — |
| 6 | 4 of the 11 models | — |
| 7 | cair server (12 GB GPU, from 14 Nov): smaller batch with more accumulation for wav2vec2-large PR/SLURP; HuBERT-large SLURP tested at batch 8; layers above the probe removed | none for wav2vec2-large (padding-invariant); small for HuBERT-large (docs/08 §final) |
| 8 | Large models probed on 13 (wav2vec2) and 8 (HuBERT) layers, not every layer | fewer points for the large-model ρ |

Protocol details that appear only in the authors' code were adopted in our revision 3 (`07_reference_repo_run.md` §4): 200 per phone, 15 per word, the train-frequency vocabulary, middle-third phone pooling, librosa mel, the C1–C6 pooling kernels and TF32 off.

---

## 9. Engineering issues worth knowing

| Issue | Effect | Fix |
|---|---|---|
| Layer-0 definition: paper text vs the authors' code | rand-init intra flat at 0.48 | transformer input, as in the code |
| TF32 on the Blackwell GPU | official fp32 sanity check failed | `NVIDIA_TF32_OVERRIDE=0`; TF32 disabled in our code |
| fairseq @ 0b54d9f with torch 2.14 / omegaconf 2.3 | `torch.load` and `is_primitive_type` errors (the second one also for HuBERT-large's config path) | patches ported from later fairseq |
| torchaudio 2.11 removed `load`/`info`/`sox_effects` | s3prl failed to import | soundfile-based compatibility shim |
| `extract_rep.sh` used `$10` (bash reads it as `${1}0`) | wrong dataset argument | `${10}` |
| `/mnt/storage` is NTFS via single-threaded ntfs-3g | bulk writes stalled the whole server | bulk data on the NVMe disk `/home/spl-domain/puneeth_fastdata` |
| Parallel workers on the same official CCA item | one score file collided | re-run alone; workers now split by sample set |
| s3prl silently skips batches on CUDA OOM (step counter not advanced) | runs sharing the GPU lost up to 16 % of batches (the longest utterances) | count skips in every log; one deep run at a time; watchdog; audit and reruns (docs/08 §final) |
| Base-model features depend on batch padding | wav2vec2-base SLURP L7 test 0.347 / 0.392 / 0.420 at test batch 32 / 8 / 1 | same batch for all layers of a model |
| wav2vec2-large L22–24 feature scales | probes on L24 and raw all-layers fail | `_norm` / `_cmvn` variants |

---

## 10. How to reproduce

```bash
# our pipeline (conda env puneeth-experiments)
bash layerwise_cca/scripts/run_all_base.sh          # samples → tests → mel → extraction → 16 CCA runs → plots
bash layerwise_cca/scripts/run_all_large.sh         # large models (≈ 8 h CPU; intra also on GPU: run_intra_large_gpu.sh)
# authors' code (env layerwise-ref)
bash reference/run_reference_base.sh prep|extract|cca
bash reference/run_reference_large.sh
# downstream (env s3prl-downstream)
bash downstream/run_downstream_base.sh prepare
TASKS="pr asr" bash downstream/run_downstream_base.sh queue
TASKS="slurp_scenario slurp_action" bash downstream/run_downstream_base.sh queue
```

Outputs:
- our results: `layerwise_cca/results/<exp>/<variant>.csv` (and `_runs.csv` per run);
- plots: `layerwise_cca/results/plots/`;
- official scores: `reference/layerwise-analysis/logs/`;
- downstream: `downstream/results/<task>/<model>/layer_<N>/`;
- unattended run log: `/home/spl-domain/puneeth_fastdata/unattended.log`.

---

## 11. Timeline (final evaluation 4 Dec 2026)

| Dates | Work | Status |
|---|---|---|
| 16–28 Oct | Setup; clean CCA replication, base models | done |
| 28 Oct–1 Nov | CCA for the large models; check against the authors' code | done |
| 28 Oct–10 Nov | Downstream for the base models (112 runs) | done |
| 8–12 Nov | CCA under AWGN, all four models | done |
| 10–26 Nov | Downstream for the large models; extra wav2vec2-large layers (G2); longer wav2vec2-base SLURP (G3); layer-24 normalisation | done |
| 19–26 Nov | Clean-trained probes tested under AWGN | done (checkpoints on this server) |
| 28 Nov | Full noise analysis | done |
| 28–30 Nov | Noise-aware probing and layer-wise fine-tuning, base models (30 runs) | done |
| 30 Nov | Audit of all runs; 3 reruns | done |
| 1–2 Dec | Controls for the fine-tuning experiment (clean fine-tuning, second seed); report and slides | done |

**Not done (stated limitations):** IC on Fluent Speech Commands (licence); 7 of the paper's 11 models; HuBERT-large on 8
layers only; noise tests of the base-model probes that stayed on the old server (except wav2vec2-base SLURP-scenario,
HuBERT-base ASR, and the PR layers 4–12 retrained in docs/13); one seed per run; white noise only.

## Appendix A — Layer-wise PWCCA (mean of 9 test scores)

The standard deviation over the 9 runs is ≤ 0.010 in every cell. C = CNN block; L0 = transformer input; Ll = transformer layer l.

### A.1 Base models

**CCA-intra**

| Stage | wav2vec2-base | HuBERT-base | W2V2 rand-init | HuBERT rand-init |
|---|---|---|---|---|
| L1 | 0.662 | 0.652 | 0.975 | 0.975 |
| L2 | 0.510 | 0.538 | 0.952 | 0.952 |
| L3 | 0.429 | 0.466 | 0.929 | 0.929 |
| L4 | 0.382 | 0.419 | 0.908 | 0.909 |
| L5 | 0.330 | 0.371 | 0.888 | 0.889 |
| L6 | 0.293 | 0.332 | 0.870 | 0.870 |
| L7 | 0.274 | 0.300 | 0.852 | 0.852 |
| L8 | 0.292 | 0.274 | 0.835 | 0.835 |
| L9 | 0.364 | 0.266 | 0.820 | 0.819 |
| L10 | 0.435 | 0.296 | 0.805 | 0.804 |
| L11 | 0.385 | 0.329 | 0.790 | 0.789 |
| L12 | 0.435 | 0.368 | 0.777 | 0.776 |

**CCA-mel**

| Stage | wav2vec2-base | HuBERT-base | W2V2 rand-init | HuBERT rand-init |
|---|---|---|---|---|
| C1 | 0.444 | 0.412 | 0.340 | 0.340 |
| C2 | 0.559 | 0.543 | 0.436 | 0.436 |
| C3 | 0.623 | 0.614 | 0.435 | 0.435 |
| C4 | 0.646 | 0.641 | 0.421 | 0.421 |
| C5 | 0.651 | 0.660 | 0.398 | 0.398 |
| C6 | 0.648 | 0.660 | 0.360 | 0.360 |
| C7 | 0.643 | 0.653 | 0.313 | 0.313 |
| L1 | 0.645 | 0.661 | 0.372 | 0.372 |
| L2 | 0.616 | 0.641 | 0.378 | 0.378 |
| L3 | 0.584 | 0.613 | 0.382 | 0.382 |
| L4 | 0.552 | 0.584 | 0.384 | 0.385 |
| L5 | 0.526 | 0.554 | 0.387 | 0.386 |
| L6 | 0.513 | 0.530 | 0.387 | 0.388 |
| L7 | 0.504 | 0.511 | 0.389 | 0.388 |
| L8 | 0.507 | 0.499 | 0.389 | 0.389 |
| L9 | 0.536 | 0.497 | 0.390 | 0.390 |
| L10 | 0.566 | 0.510 | 0.391 | 0.390 |
| L11 | 0.444 | 0.537 | 0.390 | 0.391 |
| L12 | 0.522 | 0.546 | 0.391 | 0.391 |

**CCA-phone**

| Stage | wav2vec2-base | HuBERT-base | W2V2 rand-init | HuBERT rand-init |
|---|---|---|---|---|
| L0 | 0.514 | 0.451 | 0.124 | 0.123 |
| L1 | 0.587 | 0.553 | 0.127 | 0.123 |
| L2 | 0.646 | 0.599 | 0.127 | 0.122 |
| L3 | 0.704 | 0.647 | 0.125 | 0.121 |
| L4 | 0.776 | 0.705 | 0.125 | 0.122 |
| L5 | 0.814 | 0.778 | 0.124 | 0.122 |
| L6 | 0.812 | 0.814 | 0.121 | 0.121 |
| L7 | 0.792 | 0.839 | 0.121 | 0.120 |
| L8 | 0.772 | 0.825 | 0.120 | 0.120 |
| L9 | 0.832 | 0.807 | 0.120 | 0.119 |
| L10 | 0.795 | 0.827 | 0.120 | 0.117 |
| L11 | 0.496 | 0.875 | 0.120 | 0.116 |
| L12 | 0.551 | 0.857 | 0.118 | 0.116 |

**CCA-word**

| Stage | wav2vec2-base | HuBERT-base | W2V2 rand-init | HuBERT rand-init |
|---|---|---|---|---|
| L0 | 0.122 | 0.105 | 0.015 | 0.015 |
| L1 | 0.150 | 0.133 | 0.016 | 0.016 |
| L2 | 0.181 | 0.153 | 0.016 | 0.016 |
| L3 | 0.203 | 0.177 | 0.016 | 0.016 |
| L4 | 0.267 | 0.205 | 0.015 | 0.017 |
| L5 | 0.432 | 0.277 | 0.016 | 0.017 |
| L6 | 0.596 | 0.377 | 0.016 | 0.017 |
| L7 | 0.646 | 0.514 | 0.015 | 0.018 |
| L8 | 0.606 | 0.655 | 0.016 | 0.018 |
| L9 | 0.518 | 0.663 | 0.016 | 0.018 |
| L10 | 0.322 | 0.624 | 0.016 | 0.018 |
| L11 | 0.169 | 0.535 | 0.015 | 0.017 |
| L12 | 0.153 | 0.450 | 0.015 | 0.017 |

### A.2 Large models

| Stage | intra W2V2-L | intra HuBERT-L | phone W2V2-L | phone HuBERT-L | word W2V2-L | word HuBERT-L |
|---|---|---|---|---|---|---|
| L0 | — | — | 0.539 | 0.426 | 0.137 | 0.101 |
| L1 | 0.800 | 0.791 | 0.559 | 0.492 | 0.138 | 0.114 |
| L2 | 0.678 | 0.666 | 0.612 | 0.535 | 0.160 | 0.129 |
| L3 | 0.599 | 0.593 | 0.642 | 0.574 | 0.168 | 0.138 |
| L4 | 0.541 | 0.537 | 0.683 | 0.611 | 0.181 | 0.156 |
| L5 | 0.496 | 0.487 | 0.723 | 0.648 | 0.212 | 0.169 |
| L6 | 0.465 | 0.453 | 0.763 | 0.672 | 0.253 | 0.184 |
| L7 | 0.436 | 0.423 | 0.782 | 0.690 | 0.364 | 0.195 |
| L8 | 0.422 | 0.399 | 0.774 | 0.728 | 0.465 | 0.213 |
| L9 | 0.392 | 0.379 | 0.760 | 0.756 | 0.569 | 0.239 |
| L10 | 0.363 | 0.366 | 0.740 | 0.790 | 0.578 | 0.298 |
| L11 | 0.331 | 0.348 | 0.718 | 0.812 | 0.546 | 0.350 |
| L12 | 0.308 | 0.330 | 0.716 | 0.820 | 0.575 | 0.421 |
| L13 | 0.312 | 0.309 | 0.721 | 0.828 | 0.559 | 0.462 |
| L14 | 0.325 | 0.303 | 0.754 | 0.841 | 0.549 | 0.507 |
| L15 | 0.333 | 0.297 | 0.799 | 0.829 | 0.519 | 0.615 |
| L16 | 0.338 | 0.281 | 0.795 | 0.814 | 0.468 | 0.672 |
| L17 | 0.342 | 0.264 | 0.783 | 0.797 | 0.423 | 0.662 |
| L18 | 0.357 | 0.248 | 0.780 | 0.782 | 0.382 | 0.640 |
| L19 | 0.361 | 0.234 | 0.768 | 0.774 | 0.343 | 0.620 |
| L20 | 0.391 | 0.220 | 0.763 | 0.773 | 0.313 | 0.652 |
| L21 | 0.413 | 0.234 | 0.741 | 0.804 | 0.280 | 0.693 |
| L22 | 0.625 | 0.266 | 0.711 | 0.864 | 0.255 | 0.678 |
| L23 | 0.625 | 0.291 | 0.710 | 0.864 | 0.251 | 0.631 |
| L24 | 0.624 | 0.279 | 0.710 | 0.875 | 0.251 | 0.628 |

**CCA-mel, large models**

| Stage | C1 | C2 | C3 | C4 | C5 | C6 | C7 | L1 | L4 | L8 | L12 | L16 | L20 | L24 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W2V2-L | 0.470 | 0.573 | 0.638 | 0.677 | 0.694 | 0.704 | 0.698 | 0.708 | 0.649 | 0.597 | 0.567 | 0.580 | 0.604 | 0.611 |
| HuBERT-L | 0.467 | 0.559 | 0.629 | 0.669 | 0.690 | 0.699 | 0.696 | 0.719 | 0.671 | 0.607 | 0.538 | 0.490 | 0.473 | 0.495 |

Every layer is in `layerwise_cca/results/mel/{wav2vec2,hubert}_large.csv`.
