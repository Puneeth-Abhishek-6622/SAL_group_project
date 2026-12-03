# Layer-wise CCA Analysis — Implementation Plan

**Paper:** Pasad, Shi, Livescu, *Comparative Layer-wise Analysis of Self-Supervised Speech Models*, ICASSP 2023 (arXiv:2211.03929v3), file `sal_final_dataset/2211.03929v3.pdf`.
**Scope of this phase:** `wav2vec2-base` and `hubert-base-ls960` only. `*-large` (24 layers) is a later extension.
**Status:** Phase 1 (base models, clean) **COMPLETE** 2026-10-28. Steps 1–5 are done; see docs 01–05. Step 6 (large models / degraded conditions) has not started.
**Date written:** 2026-10-28

---

## 1. What the paper does (summary used for the implementation)

The paper uses **projection-weighted CCA (PWCCA)** to measure how much information of a given type each layer of a pre-trained model holds. Every layer is compared against four "views":

| Experiment | Paper fig. | View X (model) | View Y (property) | Unit of analysis |
|---|---|---|---|---|
| **CCA-intra** (similarity with local features) | Fig. 1 | transformer layer *l* | layer 0 = CNN encoder output | frame |
| **CCA-mel** | Fig. 2 | CNN layers C1–C7 and transformer layers T1–T12 | 80-dim log-mel filterbank | frame |
| **CCA-phone** | Fig. 3 | layers 0–12 | one-hot phone label (39 classes) | phone segment |
| **CCA-word** | Fig. 4 | layers 0–12 | one-hot word label (500 classes) | word segment |

The protocol details given in the paper (Sec. 3–4):

* **Data:** LibriSpeech **dev-clean**, the same split we already have.
  * Frame level: **500 utterances**, about 180k frames.
  * Phone and word level: about **7k segments** per sample set, covering **39 phones** and **500 words**.
* **Sampling and splits:** draw **3 sample sets**. Split each into **10 folds**: 8 train (to learn the projections), 1 dev (to tune regularisers ε_x, ε_y), 1 test.
  * Repeat the train/dev/test split **3 times** per sample set.
  * The reported score is the **mean of 9 test scores**.
* **PWCCA:** regularised covariances (Σ_xx + ε_x I, Σ_yy + ε_y I). The canonical correlations ρ_i are weighted by how much of X each canonical direction accounts for. The maximum score is 1.
* **Discrete labels** (phone, word) are turned into one-hot vectors.
* **Baseline:** a **randomly initialised** model with the same architecture ("rand-init").
* **Layer 0** is the output of the CNN feature encoder.

The paper also has a downstream-task section (SUPERB PR/ASR, SLURP, IC, Figs. 5–7). That section trains task models on every layer, which is far more expensive than the CCA analysis. **It is out of scope for this phase unless you ask for it** (see open questions).

Reference code exists at github.com/ankitapasad/layerwise-analysis. We implement **from scratch**, as you asked. That repo is used only to cross-check numbers, never copied.

---

## 2. What already exists (audit of the two directories)

### `sal_final_dataset/`
| Item | State | Use in this plan |
|---|---|---|
| `LibriSpeech/dev-clean` | 2,703 utterances, 40 speakers, FLAC 16 kHz | source audio |
| `mfa_output/phone_boundaries.csv` | 206,977 phone intervals, **all 2,703 utterances aligned** | phone segments |
| `mfa_output/word_boundaries.csv` | 54,402 word intervals, 8,332 word types | word segments |
| MFA phone set | ARPAbet with stress (69 symbols) plus `sil`. **Removing the stress digits gives exactly the standard 39 phones**, matching the paper. | label mapping |
| `simulation_runs/dev_clean_full/` | 9 conditions × 2,703 = 24,327 WAVs: clean, AWGN at 0/5/10/20 dB, low-pass at 1000/2000/3400/4000 Hz | optional degraded-speech extension |
| `channel-simulation/simulators/digital.py` | the low-pass filter is **causal** (`lfilter`, order-10 Butterworth) | I measured its group delay: ≤ 1.1 ms (1 kHz cutoff), ≤ 0.3 ms (≥ 3.4 kHz). That is much less than one 20 ms model frame, so **clean MFA boundaries are valid for degraded audio**. AWGN does not shift time. |

### `sal_project_experiments/`
| Item | State | Use in this plan |
|---|---|---|
| `models/fairseq/wav2vec2_base.pt`, `hubert_base_ls960.pt` | official fairseq checkpoints | reused |
| conda env `puneeth-experiments` | Python 3.11, torch 2.14 + CUDA, fairseq 0.12.2, h5py, scipy, sklearn | reused |
| GPU | RTX PRO 4000, 24 GB | enough for base models (and large models later) |
| `scripts/01_extract_layerwise.py` | stores **only 10 evenly spaced frames per utterance** | **cannot be reused for the paper's experiments**: phone and word pooling needs every frame inside a segment, and the frame-level experiments need ~360 frames per utterance. Its forward-hook logic (CNN output plus 12 transformer-layer outputs) is correct, and the new extractor follows the same approach. |
| `scripts/03_compute_pwcca.py` | clean-vs-degraded PWCCA (a different question from the paper) | **left untouched**. A new, tested PWCCA module is written for this work. |
| `features/layerwise/*_sampled10_layerwise.h5` | 8.4 GB | left untouched |

**Decision:** the existing pipeline (`scripts/00`–`04`) is **not modified**. All new code goes into a separate, self-contained package, so earlier results stay reproducible.

---

## 3. Directory layout to be created

```
sal_project_experiments/
├── docs/
│   ├── 00_PLAN.md                  ← this file
│   ├── 01_data_preparation.md      ← written when step 1 is done (counts, choices, checks)
│   ├── 02_feature_extraction.md
│   ├── 03_pwcca_implementation.md  ← maths, unit tests, sanity checks
│   ├── 04_experiments.md           ← exact commands, configs, runtimes
│   └── 05_results.md               ← plots, tables, comparison with the paper
└── layerwise_cca/                  ← new code (nothing outside it is edited)
    ├── configs/
    │   └── base_models.yaml        ← models, paths, seeds, sample sizes, ε grid
    ├── lwcca/                      ← python package
    │   ├── paths.py                ← every path in one place
    │   ├── alignments.py           ← MFA CSV → per-utterance phone/word segments (39-phone map)
    │   ├── sampling.py             ← utterance, phone, and word sample sets (seeded)
    │   ├── models.py               ← fairseq load (pretrained / rand-init); hooks for C1..C7, T0..T12
    │   ├── mel.py                  ← 80-dim log-mel computed on the model's frame grid
    │   ├── pooling.py              ← segment boundaries → frame indices → mean-pooled vectors
    │   ├── pwcca.py                ← regularised CCA + PWCCA (from scratch, NumPy/Torch)
    │   └── evaluate.py             ← 3 sets × 3 splits × (8/1/1 folds) protocol, ε grid search
    ├── scripts/
    │   ├── 01_prepare_samples.py
    │   ├── 02_extract_representations.py
    │   ├── 03_run_cca.py           ← --exp {intra,mel,phone,word}
    │   ├── 04_plot_results.py
    │   └── run_all_base.sh
    ├── tests/test_pwcca.py         ← synthetic-data tests (see §5 step 3)
    ├── data/                       ← sample lists (JSON/CSV), small
    ├── features/                   ← extracted / pooled representations (HDF5)
    └── results/                    ← CSV scores + PNG plots per experiment
```

---

## 4. Implementation choices and the reasons for them

| # | Choice | Reason |
|---|---|---|
| 1 | **Model frame grid:** 20 ms stride, 25 ms receptive field. Frame *t* covers samples [320t, 320t+400). | Exact for the wav2vec2 and HuBERT CNN (kernels 10,3,3,3,3,2,2; strides 5,2,2,2,2,2,2). |
| 2 | **Segment → frames:** frame *t* belongs to segment [s, e] if its **centre** (320t + 200)/16000 s lies in [s, e). Segments shorter than one frame take the nearest frame. | Standard mapping. It keeps very short phones (MFA minimum 30 ms) from being dropped. |
| 3 | **Segment representation = mean of its frames** for every layer. | **Verified:** the reference repo's README says "Mean-pooled phone-level / word-level representations". The paper itself does not state the pooling. |
| 4 | **Phone labels:** remove stress digits (AH0 → AH). Drop `sil`, `spn`, and empty labels. This leaves 39 classes. | Matches the paper's 39 phones. |
| 5 | **Word labels:** the **500 most frequent words** in dev-clean (lower-cased). Sample about 14 instances per word to reach about 7k segments. Words with fewer instances use all of them. | The paper says "500 words, ~7k instances". The exact selection rule is not given, so this is an assumption to record. Sampling a capped number per word stops "the" (3,448 tokens) from dominating. |
| 6 | **Phone sampling:** about 180 instances per phone class (39 × 180 ≈ 7k), or all instances of rare phones (ZH: 100). | Roughly balanced, about 7k in total, as in the paper. |
| 7 | **Frame-level sampling:** 500 random utterances per sample set (≈ 180k frames). Mel features use the same frames. | Matches the paper. |
| 8 | **Mel features:** 80 log-mel bins, `n_fft`=400, hop=320, `center=False`. This produces exactly the model's frame count, one-to-one with no interpolation. | Keeps frame alignment exact. |
| 9 | **CNN layers C1–C7 for CCA-mel:** each conv layer has a different frame rate. Its output is average-pooled onto the 20 ms grid using that layer's receptive-field arithmetic. | Needed for Fig. 2. *Assumption, documented.* |
| 10 | **Layer 0** = transformer input, LayerNorm(proj(CNN) + pos_conv), 768-d. *(Revised during step 4: the plan originally said the 512-d CNN output. The authors' reference code uses the transformer input; see `02_feature_extraction.md`.)* Transformer layer *l* = output of block *l* (768-d). Waveform normalisation follows each checkpoint's config (both: off). | Matches the reference implementation. |
| 11 | **rand-init:** the same fairseq architecture, built from the checkpoint config with the weights left at their initial values. The seed is fixed. | Paper's baseline. |
| 12 | **PWCCA:** whiten with (Σ + εI)^{-1/2}, take the SVD for ρ_i and the canonical directions. Learn on train; on test, **project with the learned directions and compute correlations on test data**. Projection weights (Morcos et al. 2018) are computed on the lower-dimensional view, as in the reference code *(revised; see `03_pwcca_implementation.md`)*. | The paper's protocol learns the projections on train and reports test scores. |
| 13 | **ε grid:** ε_x, ε_y ∈ {1e-8, 1e-6, 1e-4, 1e-2, 1e-1} (relative to the trace-normalised covariance). Pick the best on dev and report on test. | The paper tunes ε on dev; the grid itself is not given. |
| 14 | **Storage:** store only what CCA needs: pooled segment vectors (about 7k × 13 × 768 per set) and the sampled utterances' frames. No full-dataset dumps. | A full-frame dump of dev-clean would be about 20 GB per model in fp16 and is not needed. |
| 15 | Everything is **seeded** (seed 2026 + set index). Sample lists are saved to `data/` so every run uses identical samples. | Reproducibility. |

---

## 5. Step-by-step work plan

Each step ends with a written doc and a check that must pass before the next step starts.

**Step 1: data preparation** (`01_prepare_samples.py`, doc `01_data_preparation.md`)
- Parse the MFA CSVs, apply the 39-phone map, build the top-500 word list.
- Create 3 seeded sample sets for each of: frame (500 utterances), phone (~7k), word (~7k).
- Each set gets 3 train/dev/test splits: 10 folds, split 8/1/1.
- *Checks:*
  - every segment lies inside its audio duration;
  - class counts are reported;
  - no segment appears in both train and test of the same split.

**Step 2: representation extraction** (`02_extract_representations.py`, doc `02_feature_extraction.md`)
- For each model (pretrained and rand-init), run each needed utterance once.
- Hook C1–C7 and T0–T12, then write the frame-level and segment-pooled features.
- *Checks:*
  - frame count equals ⌊(N − 400)/320⌋ + 1;
  - no NaN or Inf values;
  - the hooked T12 output equals fairseq `extract_features` output (max abs diff < 1e-4);
  - the mel frame count equals the model frame count.

**Step 3: PWCCA implementation and tests** (`pwcca.py`, `tests/test_pwcca.py`, doc `03_pwcca_implementation.md`)
- Unit tests on synthetic data:
  1. Y = random rotation of X → score ≈ 1.
  2. Independent X, Y → score ≈ 0 on held-out data.
  3. Y = linear map of the first k dims of X plus noise → known correlations recovered.
  4. Score is invariant to invertible linear transforms of X.
  5. Agreement with `sklearn.cross_decomposition.CCA` on the top canonical correlation.

**Step 4: experiments**
- Run CCA-intra, CCA-mel, CCA-phone, and CCA-word for wav2vec2-base, HuBERT-base, and their rand-init versions.
- Settings: 3 sets × 3 splits, ε tuned on dev.
- Output: `results/<exp>/<model>.csv` with layer, mean, std, and the 9 individual scores.

**Step 5: plots and comparison with the paper** (doc `05_results.md`)
- Reproduce Figs. 1–4 (12-layer panels) for the two models plus rand-init.
- Compare with the paper's expected trends:
  - **wav2vec2:** autoencoder-like CCA-intra (high → low → high). Phone and word content peak in the middle layers, then drop in the last layers.
  - **HuBERT:** phone and word content keep rising until about T9–T11 and do not drop sharply at the end.
  - **Mel:** peaks at the last CNN layers and the first transformer layers.
  - **rand-init:** flat and low for phone and word.

  Any deviation is written up and explained.

**Step 6 (after approval): extensions**
- **6a:** `wav2vec2-large` / `hubert-large` (24 layers). The same code is driven by config; download the checkpoints first.
- **6b (optional):** repeat CCA-phone, CCA-word, and CCA-mel on the 8 degraded conditions. This uses clean MFA boundaries, which remain valid (see §2), and shows how channel degradation moves phonetic and lexical content across layers.

**Rough compute budget (base models):**
- Extraction: under 15 min per model on the GPU.
- PWCCA: (13 layers + 7 CNN) × 4 experiments × 9 runs × 25 ε pairs per model. With 768-d covariance these are cheap; about 30–60 min per model on CPU/GPU.

---

## 6. Decisions (answered 2026-10-28)

1. **Degraded conditions:** phase 1 is the **clean replication only**. The 8 degraded conditions are a later extension (step 6b).
2. **Downstream SUPERB tasks:** **skipped** for now. Only the CCA analyses (Figs. 1–4) are in scope.
3. **rand-init baseline:** included.
