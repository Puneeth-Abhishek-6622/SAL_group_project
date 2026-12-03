# 11 — Layer-wise CCA under noise (AWGN)

Started 8 Nov 2026. Plan: docs/10_final_report.md §11.

## Question
Which layers keep phone, word and acoustic (mel) information when the input is noisy, and does the
paper's layer-wise picture change under noise?

## Data
`/mnt/storage/puneeth/sal_final_dataset/simulation_runs/dev_clean_full` (made earlier in the SAL project):
all 2,703 dev-clean utterances, 16 kHz float WAV, same length as the clean files, validated
(`validation_report.json`: 24,327 / 24,327 rows pass).

| Condition key | Directory | Notes |
|---|---|---|
| `awgn20`, `awgn10`, `awgn5`, `awgn0` | `awgn/snr_{20,10,5,0}_db` | white Gaussian noise, achieved SNR within ±0.25 dB, per-utterance seed in `metadata.csv` |
| `lp4000`, `lp3400`, `lp2000`, `lp1000` | `bandwidth/cutoff_{…}_hz` | low-pass; optional |

## Protocol
- The model sees the degraded audio. Everything else is identical to the clean runs (revision 3): the same
  sample sets, folds, ε grid and pooling.
- CCA targets stay **clean**: phone and word identities from the clean alignments, and the clean log-mel
  (`mel_ref`). So mel CCA measures how much of the *clean* acoustics a layer still carries.
- Intra (layer vs the model's own CNN output, both noisy) is not run by default: it is the slowest analysis
  (≈ 4 h per base model) and the least informative here. It can be added with `EXPS=intra`.

## Code changes
- `lwcca/paths.py`: `SIM_DIR`, `CONDITIONS`, and `audio_path()` reads the degraded WAV when the env var
  `LWCCA_CONDITION` is set (empty = clean, unchanged behaviour).
- `scripts/02_extract_representations.py`: `--condition`; features go to `<variant>__<condition>`;
  the condition is recorded in `frames.h5` attributes and `summary.json`.
- `scripts/run_noise.sh` (new): extraction on the GPU one at a time (≈ 6 min per base model), then the
  phone, word and mel CCA on the CPU, 3 workers × 4 BLAS threads. Results:
  `results/{phone,word,mel}/<variant>__<condition>.csv`; logs in `logs/noise/`.
- Disk: ≈ 16 GB of features per base model and condition (≈ 31 GB for large) on the NVMe disk.

## Runs
| Date | Models | Conditions | Analyses | Status |
|---|---|---|---|---|
| 8 Nov | wav2vec2-base, HuBERT-base | awgn20, awgn10, awgn5, awgn0 | phone, word, mel | done (8 Nov 16:26) |
| 10 Nov | wav2vec2-large, HuBERT-large | awgn10 | phone, word, mel | running (disk: 31 GB per model and condition) |

## First result (sanity check)
wav2vec2-base, phone CCA, 20 dB vs clean: layer 0 0.514 → 0.443, layer 5 0.814 → 0.770,
layer 9 0.832 → 0.821, layer 11 0.496 → 0.568. Early layers lose the most; the peak layer (9) is unchanged.

## Base-model results (peak layer, PWCCA)

| Analysis | Model | clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| phone | wav2vec2-base | L9 0.83 | L9 0.82 | L9 0.74 | L9 0.59 | L5 0.40 |
| phone | HuBERT-base | L11 0.88 | L11 0.86 | L11 0.81 | L11 0.72 | L11 0.53 |
| word | wav2vec2-base | L7 0.65 | L7 0.62 | L7 0.47 | L8 0.30 | L7 0.12 |
| word | HuBERT-base | L9 0.66 | L9 0.65 | L9 0.58 | L9 0.46 | L9 0.25 |
| mel | wav2vec2-base | C5 0.65 | T1 0.62 | T1 0.58 | T2 0.56 | T2 0.52 |
| mel | HuBERT-base | T1 0.66 | T1 0.62 | T1 0.58 | T2 0.56 | T2 0.53 |

Observations:
- HuBERT is markedly more robust: at 0 dB its phone peak keeps 0.53 (wav2vec2 0.40) and its word peak 0.25 (0.12).
- The peak layers do not move with noise, except wav2vec2 phone at 0 dB, where the curve flattens and peaks at L5.
- Early layers lose the most phone information; the peak layers lose little at 20 dB.
- Mel (clean target): the CNN layers lose more than the first transformer layers, so the mel peak moves from
  the CNN to T1/T2 under noise.
- wav2vec2's top layers (L11, L12) gain phone CCA at 20 dB and 10 dB (0.50 → 0.57/0.59). Not explained yet; to check.

## Full noise analysis (28 Nov 2026; `downstream/noise_analysis.py`, outputs in `downstream/summary/noise/`)

Data: layer-wise CCA on AWGN dev-clean for all four models (phone, word, mel; clean + 20/10/5/0 dB) and clean-trained
probes tested on AWGN test sets: all large-model tasks, wav2vec2-base SLURP-scenario, HuBERT-base ASR (layers 0, 1, 10,
11, 12; the other base checkpoints are on the old server).

1. **CCA retention (noisy / clean, mean over layers)** falls with SNR and is ordered mel > phone > word for every
   model (0 dB: mel 0.80-0.90, phone 0.43-0.56, word 0.21-0.38). Word content is the most fragile. HuBERT keeps more
   than wav2vec2 at the same size (phone at 0 dB: HuBERT-base 0.56 vs wav2vec2-base 0.50; large 0.53 vs 0.43).
2. **CCA peak layer** stays put for the HuBERT models down to 5 dB (phone L11 / L22-24, word L9 / L21) but moves
   down for wav2vec2 at low SNR (wav2vec2-base phone L9 -> L5 at 0 dB; wav2vec2-large phone L15 -> L7 at 5 dB, word
   L10 -> L9). File `cca_peaks.csv`, figure `cca_retention.png`.
3. **Best downstream layer under noise** (`best_layer_shift.csv`): for HuBERT it is stable to 5-10 dB (ASR L21 at every
   SNR; PR L24 -> L21/L20 only at 5/0 dB); for wav2vec2-large it moves to lower layers as noise grows (PR L16 -> L10 ->
   L8; ASR L15 -> L18/L20 at 20-10 dB, then L16 -> L8). The gain from switching to the noisy best layer is small
   (< 1.5 points) except at 0 dB (wav2vec2-large PR: 17.0 vs -5.8 for the clean-best layer). Layer 24 of wav2vec2-large
   becomes "best" on SLURP at 5/0 dB only because it predicts a single class (29.0 % = majority, clean or noisy).
4. **Best-layer retention** (`model_robustness.csv`): HuBERT-large > wav2vec2-large on every task and SNR (ASR at
   10 dB: 0.92 vs 0.62; PR: 0.87 vs 0.64). HuBERT-base ASR (0.86 at 10 dB) is as robust as HuBERT-large PR.
5. **Does the CCA drop predict the task drop?** Over layers, CCA retention and task retention correlate strongly at 20
   and 10 dB for ASR and PR (rho 0.79-1.00, phone and word), weakly for SLURP, and the link breaks at 5-0 dB, where
   the task scores of all layers are near the floor (`retention_link.csv`).
6. **Clean CCA still predicts the noisy layer ranking** about as well as the noisy CCA does down to 5 dB (CCA-word vs
   noisy task, HuBERT: 0.86-0.98 at 20-5 dB), so no noisy CCA is needed to choose layers for moderate noise; at 0 dB
   both fail for wav2vec2 (`clean_cca_predicts.csv`).
7. **SNR at which a layer loses half its score** (`snr50.csv`, linear between measured SNRs): for ASR and PR it falls
   steadily with depth, so deeper layers are more robust: layer 0 already halves at 16-19 dB in every model, the best
   layers only at 3.5-4 dB for HuBERT (base ASR L10-11 3.2-3.3, large ASR L21 3.5, PR L21 3.6) but at about 8 dB for
   wav2vec2-large (ASR L15-20 8.2-8.3, PR 7.6-8.0). SLURP values are irregular (scores near chance at low SNR).
   wav2vec2-large L24 shows "< 0" only because its score is at the floor already when clean.

Follow-up experiment (noise-trained probes and layer-wise fine-tuning, base models): docs/13.
