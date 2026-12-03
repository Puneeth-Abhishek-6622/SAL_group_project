# Step 5 — Results and Comparison with the Paper (base models, clean dev-clean)

> **Revision 3 (final, 2026-10-29).** Settings now follow the authors' code:
> - 200 samples per phone and 15 per word;
> - the 500 most frequent words in the LibriSpeech *train* set;
> - reference segment pooling, using the middle third of each phone;
> - librosa 0.9.1 log-mel on a 10 ms grid, with CNN blocks C1–C6 box-pooled onto that grid;
> - true fp32 (TF32 off).
>
> See `07_reference_repo_run.md` §4. The figure linked below is regenerated from these runs. Tables §1–§4 further down are the **revision-2** numbers, kept for the record; the revision-3 summary is:
>
> | Analysis | W2V2-base | HuBERT-base | Rand-init | Change vs rev 2 |
> |---|---|---|---|---|
> | Intra | 0.66 (T1) → min 0.27 (T7) → 0.44 (T12) | 0.65 → min 0.27 (T9) → 0.37 | 0.975 → 0.777 | ≤ 0.002 |
> | Mel | peak 0.65 (C5/T1); T11 dip 0.44 | peak 0.66 (C5/T1) | ≈ 0.39 in T layers; C7 0.31 | **≈ −0.05** (prescribed mel); shape unchanged |
> | Phone | 0.51 (L0) → 0.83 (L9) → 0.50 (L11) → 0.55 | 0.45 → 0.88 (L11) → 0.86 | ≈ 0.12 | ≤ 0.04 |
> | Word | 0.12 → **0.65 (L7)** → 0.15 | 0.11 → **0.66 (L9)** → 0.45 | ≈ 0.016 | ≤ 0.01 |
>
> - Std over the 9 runs is ≤ 0.010 everywhere.
> - The authors' own code on the same models gives phone scores about 0.03–0.04 lower than ours (sample set 1: W2V2 L9 0.80 vs 0.83; see doc 07). The only remaining protocol difference is the ε regulariser scaling and grid.

**Status:** DONE, 2026-10-28 (revision 2, final)
**Figures:** `layerwise_cca/results/plots/` (`all_base.png` plus one PNG per experiment)
**Numbers:** `layerwise_cca/results/<exp>/<variant>.csv`. Each value is the mean ± std of 9 test scores (3 sample sets × 3 splits).

![All four experiments](../layerwise_cca/results/plots/all_base.png)

- Solid lines are the pretrained models; dashed lines with hollow markers are rand-init.
- Blue = wav2vec2-base, orange = HuBERT-base. The shaded bands (±1 std) are mostly thinner than the lines: std ≤ 0.011 everywhere.
- The two rand-init curves overlap almost exactly (see the note in `02_feature_extraction.md`).

> Paper values below are **read off the paper's figures by eye** (about ±0.05). They are approximate guides, not published numbers. The paper's "W2V2"/"HuBERT" 12-layer panels are the base ("small") models used here.

## 1. CCA-intra: similarity with layer 0 (paper Fig. 1)
| Layer | W2V2 | HuBERT | W2V2 rand | HuBERT rand |
|---|---|---|---|---|
| T1 | 0.663 | 0.653 | 0.975 | 0.975 |
| T4 | 0.382 | 0.420 | 0.907 | 0.907 |
| T7 | **0.274** (min) | 0.300 | 0.851 | 0.850 |
| T9 | 0.365 | **0.266** (min) | 0.818 | 0.817 |
| T10 | 0.435 | 0.296 | 0.803 | 0.802 |
| T12 | 0.434 | 0.369 | 0.775 | 0.774 |

**Comparison with the paper:**
- **Matches.** Both models drop from about 0.6 at T1 to their lowest point in the middle layers.
- W2V2 shows the paper's **autoencoder-like rebound** in the final layers: from 0.27 at T7 up to 0.43–0.44 at T10/T12. That is expected for a model whose objective reconstructs (contrastively) the local features.
- HuBERT's minimum is later (T9), and its rebound is weaker (0.37). This also matches the paper, which says the autoencoder-like behaviour is "less prominent in models that recover an intermediate transformer layer".
- Rand-init stays high and decays slowly (0.975 → 0.775). The paper shows about 0.95 → 0.78.

## 2. CCA-mel: similarity with the 80-d log-mel (paper Fig. 2)
| Stage | C1 | C3 | C5 | C7 | T1 | T4 | T7 | T10 | T11 | T12 |
|---|---|---|---|---|---|---|---|---|---|---|
| W2V2 | 0.476 | 0.673 | **0.706** | 0.687 | 0.683 | 0.583 | 0.527 | 0.595 | 0.464 | 0.552 |
| HuBERT | 0.443 | 0.663 | **0.718** | 0.699 | 0.697 | 0.619 | 0.536 | 0.534 | 0.559 | 0.569 |
| rand-init | 0.364 | 0.459 | 0.425 | 0.330 | 0.397 | 0.414 | 0.421 | 0.422 | 0.422 | 0.422 |

**Comparison with the paper:**
- **Matches.** The similarity peaks in the **last CNN blocks / first transformer layer** (about 0.70–0.72, paper about 0.75) and falls through the middle transformer layers. This is the paper's main CCA-mel finding.
- The rand-init shape also matches: about 0.36 at C1, a bump at C2–C3, a dip at C7, then a flat ~0.42 across the transformer. That is a "non-trivial trend in the CNN layers" from the architecture's inductive bias, as the paper notes, with values below the pretrained models.
- **Minor difference:** W2V2 has a small dip at T11 (0.46) between higher T10 and T12 values. The same T11 anomaly appears in CCA-phone (§3). It is a real, reproducible feature of this checkpoint: the std is 0.004.

## 3. CCA-phone: one-hot over 39 phones, mean-pooled segments (paper Fig. 3)
| Layer | 0 | 2 | 4 | 5 | 7 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|
| W2V2 | 0.501 | 0.645 | 0.776 | 0.814 | 0.784 | **0.828** | 0.789 | 0.538 | 0.565 |
| HuBERT | 0.432 | 0.600 | 0.709 | 0.781 | 0.834 | 0.797 | 0.816 | **0.872** | 0.855 |
| rand-init | 0.136 | 0.134 | 0.136 | 0.135 | 0.133 | 0.130 | 0.130 | 0.129 | 0.128 |

**Comparison with the paper:**
- **Matches.**
  - W2V2 phone content rises to a plateau in T5–T10, then **drops sharply at T11** (0.83 → 0.54), with a slight recovery at T12. The paper's W2V2 curve shows the same drop at the last layers.
  - **HuBERT keeps increasing up to T11–T12** (0.87), with no final drop. This is the paper's central contrast: "for the models trained to predict discrete units learned from an intermediate layer … phonetic information is concentrated toward higher layers".
  - Rand-init is flat and low.
- **Differences:**
  - Absolute pretrained scores are about 0.05 higher than the paper's (about 0.83/0.87 here vs about 0.78/0.82).
  - Rand-init sits at about 0.13 vs about 0.1.
  - Likely causes: our stratified 180-per-phone sampling, mean-pooling over frame-centre membership, and a different ε parametrisation (see `03_pwcca_implementation.md` §1c).
  - The W2V2 curve also has a shallow dip at T7–T8 (0.78/0.76) before T9.

## 4. CCA-word: one-hot over 500 words, mean-pooled segments (paper Fig. 4)
| Layer | 0 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| W2V2 | 0.126 | 0.271 | 0.436 | 0.596 | **0.647** | 0.608 | 0.521 | 0.328 | 0.178 | 0.161 |
| HuBERT | 0.109 | 0.212 | 0.282 | 0.383 | 0.516 | 0.655 | **0.663** | 0.626 | 0.540 | 0.457 |
| rand-init | 0.017 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.019 | 0.018 | 0.018 |

**Comparison with the paper (closest match of the four):**
- W2V2 peaks at **T7 (0.65)** and collapses to **0.16** at T12. The paper shows about 0.6 at T7–T8, then about 0.2.
- HuBERT peaks later at **T8–T9 (0.66)** and stays at 0.46 at T12. The paper shows about 0.68 at T9, then about 0.45.
- Rand-init is about 0.02, as in the paper.
- So word content sits in the middle layers for W2V2 ("autoencoder-like") and in the upper layers for HuBERT, which reproduces the paper's conclusion.

## 5. Summary
| Paper claim (Sec. 5) | Reproduced? |
|---|---|
| Pre-training (not the architecture) causes the trends; rand-init changes little across layers | ✅ rand-init is flat for phone/word/mel-T, with a slow monotone decay for intra |
| Final CNN / first transformer layers are most correlated with mel features | ✅ peak at C5–T1 for both models |
| W2V2 is autoencoder-like: phone/word content peaks in middle layers, then drops; layer-0 similarity rebounds at the top | ✅ |
| HuBERT concentrates phone/word content in higher layers, with no sharp final drop | ✅ |
| Word content peaks later than phone content's rise, and lower in absolute value | ✅ (word ≤ 0.66; phone ≤ 0.87) |

**Known deviations:**
1. Phone scores are about 0.05 higher than the paper's.
2. A W2V2 T11 dip appears in phone and mel.
3. Frame folds are split by utterance, not by frame, which is a deliberate and more conservative choice.

None of these changes any qualitative conclusion.

## 6. Next steps (not started; awaiting your go-ahead)
1. **Large models** (`wav2vec2-large`, `hubert-large`, 24 layers, 1024-d). Download the fairseq checkpoints and add them to `configs/base_models.yaml` (or a new `large_models.yaml`). Everything else is driven by the config.
   - Expect about 3–4× runtime for intra/mel.
   - We can trim the intra ε grid to {1e-4, 1e-2, 1e-1, 1}, which covers every value the dev set picked here.
2. **Degraded conditions (step 6b):** the same four experiments on the 8 AWGN/low-pass conditions in `sal_final_dataset/simulation_runs/dev_clean_full`, reusing clean MFA boundaries. These remain valid because the filters add at most a 1.1 ms delay; see `00_PLAN.md` §2.
