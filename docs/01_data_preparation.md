# Step 1 — Data Preparation (sample sets and folds)

**Status:** DONE, 2026-10-28
**Code:**
- `layerwise_cca/scripts/01_prepare_samples.py`
- `layerwise_cca/lwcca/{alignments,sampling,paths}.py`
- config `layerwise_cca/configs/base_models.yaml`

**Outputs:** `layerwise_cca/data/samples/`

**Command:**
```bash
conda activate puneeth-experiments
cd /mnt/storage/puneeth/sal_project_experiments/layerwise_cca
python scripts/01_prepare_samples.py
```

## 1. Inputs
| Input | Path | Notes |
|---|---|---|
| Audio | `sal_final_dataset/LibriSpeech/dev-clean/<spk>/<chap>/<utt>.flac` | 2,703 utterances, all 16 kHz (asserted) |
| Phone alignments | `sal_final_dataset/mfa_output/phone_boundaries.csv` | MFA; times in seconds, 10 ms resolution |
| Word alignments | `sal_final_dataset/mfa_output/word_boundaries.csv` | MFA |

## 2. Label processing
- **Phones:**
  - MFA outputs ARPAbet with stress (69 symbols) plus `sil`. Stress digits are removed (`AH0`, `AH1`, `AH2` → `AH`). This gives **exactly the 39 standard phones**, and the script asserts it.
  - `sil`, `sp`, `spn`, and empty labels are dropped.
  - This leaves **194,876 speech phone segments**.
- **Words:**
  - Labels are lower-cased; empty labels and `<unk>` are dropped. This leaves **54,402 word segments** over **8,332 word types**.
  - The vocabulary is the **500 most frequent words**. Ties are broken alphabetically so the list is deterministic. The least frequent word in the vocabulary occurs 12 times.
- **Bounds check:** every phone and word segment lies within its audio duration (10 ms tolerance). There were **0 violations**.

## 3. Sampling protocol (paper Sec. 4)
| Span | Rule | Per set | Paper |
|---|---|---|---|
| frame | 500 random utterances, all frames | 500 utts, **174k–188k frames** | 500 utts, ~180k frames |
| phone | up to 180 random instances of each of 39 phones (ZH has only 100 in dev-clean) | **6,940 segments** | ~7k, 39 phones |
| word | up to 14 random instances of each of the 500 words | **6,873 segments** | ~7k, 500 words |

- There are **3 sample sets** per span, each with seed `2026 + k`.
- Different sets may overlap; the paper does not say otherwise.
- Capping instances per class keeps very frequent items (e.g. "the" with 3,448 tokens, "AH" with 16k) from dominating the CCA.

## 4. Train / dev / test folds
- Each sample set is randomly partitioned into **10 folds**:
  - folds 0–7 are **train** (used to learn the CCA projections);
  - fold 8 is **dev** (used to choose ε_x, ε_y);
  - fold 9 is **test** (the reported score).
- This is repeated with **3 different random partitions**, giving 3 sets × 3 splits = **9 test scores per layer**, which are averaged.
- **Phone/word spans:** folds are **stratified by label**, as in the authors' reference code. Each class is shuffled and dealt round-robin over the 10 folds, so every word has at least 8 training instances. *(Revision 2: the first version used plain random folds. The sampled items are unchanged, which was verified to be identical.)*
- **Frame span:** folds are assigned **per utterance**, giving 50 utterances in test. Adjacent frames are highly correlated. A per-frame split would put near-duplicate frames in both train and test and inflate the scores.
  - *The paper does not say which split it used. The reference code splits frames individually. Splitting by utterance is a deliberate, more conservative choice, and it may lower frame-level scores slightly compared with the paper.*
- The script asserts that no item appears in both train and test of the same split.

## 5. Output files
| File | Content |
|---|---|
| `{frame,phone,word}_set{0,1,2}.json` | `items`: utterances or `{utt_id, label, start, end}`; `folds`: 3 lists of fold ids, one per split |
| `utterance_durations.csv` | samples, seconds, and model frame count `⌊(N−400)/320⌋+1` for every utterance |
| `summary.json` | all counts above |

## 6. Run log (2026-10-28)
```
MFA: 194876 speech phone segments, 54402 word segments, 2703 utterances
Segments outside audio bounds: 0
frame_set0: 500 utts, 181035 frames | phone_set0: 6940 segs, 39 classes (100-180) | word_set0: 6873 segs, 500 classes (12-14)
frame_set1: 500 utts, 187911 frames | phone_set1: 6940 segs                        | word_set1: 6873 segs
frame_set2: 500 utts, 174104 frames | phone_set2: 6940 segs                        | word_set2: 6873 segs
Test items per split: frame 50 utts, phone 694, word 687
```
