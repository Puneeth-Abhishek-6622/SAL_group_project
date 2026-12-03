# 12 — Our results vs the paper, and the remaining gaps

10 Nov 2026, updated with the final results on 1 Dec 2026. Paper: Pasad, Shi & Livescu, ICASSP 2023 (`sal_final_dataset/2211.03929v3.pdf`).
The paper gives no tables: every paper value below is **read off its figures by eye** (about ±0.03 for ρ,
±1 point for task scores, ±0.05 for CCA). "small" in the paper = our "base".

## 1. Layer-wise CCA (paper Figs. 1–4)

| Analysis | Paper | Ours | Verdict |
|---|---|---|---|
| Intra, W2V2-small | high → dip mid → rebound at top (autoencoder-like) | min 0.27 at L7, rebound 0.43–0.44 at L10–12 | match |
| Intra, HuBERT-small | weaker rebound | min at L9, rebound to 0.37 | match |
| Intra, rand-init | ≈ 0.95 → 0.78 | 0.975 → 0.775 | match |
| Intra, W2V2-large | rebound to ≈ 0.6 at L22–24 | 0.31 at L12 → 0.62 at L22–24 | match |
| Mel | peak at last CNN / first transformer layer, ≈ 0.75 | peak C5–T1, 0.65–0.72 | shape match; values ≈ 0.03–0.08 lower |
| Phone, W2V2-small | plateau mid, sharp drop at L11 | 0.83 at L9 → 0.50 at L11 | match; ours ≈ 0.05 higher |
| Phone, HuBERT-small | rises to the top, ≈ 0.82 | peak 0.88 at L11 | match; ours ≈ 0.05 higher |
| Phone, large | W2V2 mid peak, HuBERT ≈ 0.85 at L24 | W2V2 peak L15 0.80; HuBERT L24 0.87 | match |
| Word, W2V2-small | ≈ 0.6 at L7–8, ≈ 0.2 at L12 | 0.65 at L7, 0.15 at L12 | match |
| Word, HuBERT-small | ≈ 0.68 at L9, ≈ 0.45 at L12 | 0.66 at L8–9, 0.45 at L12 | match |
| Word, W2V2-large | ≈ 0.58 at L9–11, ≈ 0.23 at L24 | 0.58 at L10 | match |
| Word, HuBERT-large | ≈ 0.68 at L21 | 0.69 at L21 | match |

The ≈ 0.05 higher phone scores also appear when we run **the authors' own code** (ours − official ≤ 0.04,
docs/07), so they come from the released code, not from our implementation.

## 2. Downstream: CCA vs task performance (paper Fig. 5, Spearman ρ, CCA-phone / CCA-word)

Final, 1 Dec 2026 (`downstream/summary/spearman.csv`). Base models: layers 0–12; wav2vec2-large: 13 layers
(0 2 4 6 8 10 12 14 15 16 18 20 24); HuBERT-large: 8 layers (0 4 8 12 16 20 21 24).

| Task | Model | Paper | Ours | Verdict |
|---|---|---|---|---|
| PR | W2V2-small | 0.79 / 0.90 | 0.80 / 0.93 | match |
| PR | HuBERT-small | 0.92 / 0.90 | 0.89 / 0.93 | match |
| ASR | W2V2-small | 0.56 / 0.66 | 0.69 / 0.83 | ours higher (same ordering: word > phone) |
| ASR | HuBERT-small | 0.92 / 0.90 | 0.92 / 0.90 | exact match |
| SLURP-scenario | W2V2-small | 0.81 / 0.99 | 0.71 / 0.88 (50k steps: 0.78 / 0.93) | lower at 15k steps; closer with longer training (G3) |
| SLURP-scenario | HuBERT-small | 0.79 / 1.00 | 0.79 / 1.00 | exact match |
| SLURP-action | both | not shown ("similar to scenario") | W2V2 0.67 / 0.84; HuBERT 0.80 / 0.995 | consistent |
| PR | W2V2-large | — | 0.86 / 0.63 | phone > word (as for ASR in the paper) |
| PR | HuBERT-large | 0.84 / 0.95 | 0.83 / 0.86 | phone matches; word lower (8 layers) |
| ASR | W2V2-large | 0.76 / 0.71 | 0.80 / 0.71 | match |
| ASR | HuBERT-large | — | 0.71 / 0.91 | |
| SLURP-scenario | W2V2-large / HuBERT-large | — | 0.49 / 0.96; 0.55 / 0.93 | word ≫ phone |
| SLURP-action | W2V2-large / HuBERT-large | — | 0.54 / 0.93; 0.55 / 0.93 | word ≫ phone |
| IC (Fluent Speech Commands) | both | W2V2 0.83 / 0.99; HuBERT 0.80 / 0.99 | **not run** | gap G1 |

("—": value not read from the paper.) Paper conclusion "semantic tasks correlate much more with CCA-word than
CCA-phone": reproduced for all six model × SLURP pairs (word 0.84–1.00 vs phone 0.49–0.80), and most clearly in the
large models. The wav2vec2-large ρ values include layer 24, whose raw score is a probe failure (feature scale,
docs/08 §final); replacing it with the normalised rerun leaves ρ unchanged, because layer 24 stays the lowest-ranked
layer either way (`summarize_output.txt`).

## 3. Best layer vs all-layers (paper Fig. 7 and Sec. 5.3; our figure `downstream/summary/plots/fig7_best_vs_all.png`)

| Task | Model | Paper best layer | Ours best layer | Paper score (best / all) | Ours (best / all) |
|---|---|---|---|---|---|
| ASR WER % | W2V2-small | L9 | **L9** | ≈ 5.8 / 6.2 | 7.10 / 7.70 |
| ASR WER % | HuBERT-small | L10 | **L10** | ≈ 6.0 / 6.2 | 7.06 / 7.57 |
| PR PER % | W2V2-small | L8 | L9 (L8: 8.1) | ≈ 6.2 / 5.5 | 7.52 / 6.68 |
| PR PER % | HuBERT-small | L10 | **L10** | ≈ 5.5 / 5.5 | 6.70 / 6.18 |
| SLURP-scen. acc % | W2V2-small | L8 | L7 (L8: 34.1); 50k steps: **L8** 41.5 | ≈ 47 / 46 | 34.7 / 28.1 (50k: 41.5 / 38.9) |
| SLURP-scen. acc % | HuBERT-small | L9 | **L9** | ≈ 63 / 62 | 57.8 / 53.4 |
| ASR WER % | W2V2-large | — | L15 | — | 4.66 / 4.50 (normalised all-layers; raw 99.6) |
| ASR WER % | HuBERT-large | — | L21 | — | 4.13 / 4.34 |
| PR PER % | W2V2-large | — | L16 | — | 8.65 / 5.16 |
| PR PER % | HuBERT-large | — | L24 | — | 4.87 / 4.44 |
| SLURP-scen. acc % | W2V2-large / HuBERT-large | — | L12 / L20 | — | 63.8 / 59.1 (norm.); 66.7 / 65.1 |
| SLURP-act. acc % | W2V2-large / HuBERT-large | — | L12 / L20 | — | 59.8 / 53.1 (norm.); 64.2 / 61.4 |

Paper claims, checked:

| Claim | Ours |
|---|---|
| (i) best single-layer ASR beats all-layers by 4–9 % relative | yes for the base models (W2V2 7.8 %, HuBERT 6.7 %) and HuBERT-large (4.8 %); **no for wav2vec2-large** (normalised all-layers 4.50 vs best layer 4.66) |
| (ii) for semantic tasks the best single layer matches or beats all-layers (exception: SLURP-action, HuBERT) | yes for all eight base/large SLURP pairs; the HuBERT SLURP-action exception does **not** appear (base 50.8 vs 46.7, large 64.2 vs 61.4) |
| (iii) the best layer is always below the top two layers | yes in 15 of 16 cases; exception HuBERT-large PR (best L24 of the tested layers; L22–23 not run) |
| semantic tasks: best layer is in the top 3 by CCA-word | yes in all 4 base cases |
| ASR and PR: best layer is in the top 6 by CCA-phone and by CCA-word | yes in all 4 base cases |
| mean ρ(layer weights, task) 0.66 vs mean ρ(CCA-word, task) 0.90 | **0.69 vs 0.90** over our 15 pairs (base 0.74 vs 0.91, large 0.63 vs 0.88; `downstream/summary/layer_weights_output.txt`) |

PR: as in the paper, all-layers is slightly better than the best single layer for PR (all four models).

## 4. Absolute downstream scores
Ours are lower than the paper's: ASR and PR by ≈ 1–1.5 points, SLURP-scenario by 5 (HuBERT) to 12 (W2V2)
points. This is expected: training was cut from SUPERB's 100k–200k steps to 5k–15k (docs/08 §budget).
Training wav2vec2-base SLURP-scenario for 50k instead of 15k steps raises every layer by 3–8 points (best L8 41.5 %)
and moves its best layer to the paper's L8, so the gap is mainly under-training. The layer ranking, which is what the
paper's analysis uses, is unaffected for PR and ASR.

## 5. Gaps (final state, 1 Dec 2026)

| # | Gap | Impact | Status |
|---|---|---|---|
| G1 | **IC task (Fluent Speech Commands) not run**; the dataset needs a licence registration | one of the paper's four tasks is missing; SLURP-action stands in for it | open (agreed scope) |
| G2 | Large-model downstream on fewer layers than the paper | large-model ρ rests on 13 (wav2vec2-large) and 8 (HuBERT-large) layers | **closed for wav2vec2-large** (layers 2, 6, 14, 18 added for all tasks); HuBERT-large stays at 8 layers |
| G3 | **W2V2 SLURP ρ lower** than the paper; accuracies 18–35 % | under-trained classifier (15k vs 200k steps) | **partly closed**: 50k steps → +3–8 points per layer, ρ 0.78 / 0.93, best layer L8 as in the paper |
| G4 | Absolute scores below the paper (§4) | presentation only; rankings hold | no (would need the full SUPERB budget) |
| G5 | Only 4 of the paper's 11 models (+ rand-init) | narrower cross-model comparison | agreed scope |
| G6 | Paper Figs. 6 and 7 for our runs | figures only | **closed**: `downstream/summary/plots/fig6_cca_vs_task.png`, `fig7_best_vs_all.png` |
| G7 | Phone CCA ≈ 0.05 above the paper | none: the authors' released code gives the same | documented, no action |
| G8 | wav2vec2-large layer 24 and raw all-layers fail to train (WER 98–99.6 %) | not in the paper (which does not report this) | explained and fixed: feature scale (L22–23 std ≈ 2000, L24 std 0.26 and nearly constant per utterance); per-frame LayerNorm fixes all-layers (ASR 4.50 %), per-utterance CMVN fixes L24 for ASR/PR (9.84 % / 18.1 %) but not SLURP (docs/08 §final) |

Beyond the paper (our extensions): the AWGN noise analysis (docs/11_noise.md) and the noise-aware probing and
layer-wise fine-tuning experiment (docs/13_noise_finetuning.md).
