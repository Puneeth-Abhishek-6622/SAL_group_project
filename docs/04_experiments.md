# Step 4 — Running the CCA Experiments

**Status:** DONE, 2026-10-28 (revision 2, final). All 16 runs (4 experiments × 4 variants) completed without errors.
**Code:**
- `layerwise_cca/scripts/03_run_cca.py`
- `layerwise_cca/lwcca/pwcca.py`

**Outputs:** `layerwise_cca/results/<exp>/`

## 1. One command for the whole phase-1 pipeline
```bash
conda activate puneeth-experiments
cd /mnt/storage/puneeth/sal_project_experiments/layerwise_cca
bash scripts/run_all_base.sh                 # samples → tests → mel → 4 extractions → 16 CCA runs → plots
bash scripts/run_all_base.sh --skip-extract  # CCA + plots only, reusing existing features
```
Individual runs:
```bash
python -u scripts/03_run_cca.py --exp {intra|mel|phone|word} --variant {wav2vec2_base|hubert_base|wav2vec2_base_randinit|hubert_base_randinit}
python scripts/04_plot_results.py
```
Logs are written to `layerwise_cca/logs/`: `run_all_base.log`, `extract_<variant>.log`, `cca_<exp>_<variant>.log`, and `test_pwcca.log`.

## 2. Experiment definitions
| `--exp` | Paper fig. | X (model) | Y (property) | Span / samples | Stages |
|---|---|---|---|---|---|
| `intra` | Fig. 1 | transformer layer l | layer 0 (transformer input) | frames, 3 × ~180k | T1–T12 |
| `mel` | Fig. 2 | CNN block C_i or layer T_l | 80-d log-mel | frames, 3 × ~180k | C1–C7, T1–T12 |
| `phone` | Fig. 3 | mean-pooled layer l | one-hot over 39 phones | 3 × 6,940 segments | 0–12 |
| `word` | Fig. 4 | mean-pooled layer l | one-hot over 500 words | 3 × 6,873 segments | 0–12 |

For each stage, the script runs 3 sample sets × 3 splits:
- learn on 8 folds;
- choose (ε_x, ε_y) from a 6 × 6 grid on the dev fold;
- report test PWCCA.

The reported value is the **mean ± std of the 9 test scores**.

## 3. Output files
| File | Columns |
|---|---|
| `results/<exp>/<variant>.csv` | `stage, mean_pwcca, std_pwcca, n_runs` |
| `results/<exp>/<variant>_runs.csv` | `stage, set, split, n_train, n_test, test_pwcca, dev_pwcca, eps_x, eps_y, top_train_corr` (one row per run) |
| `results/plots/{intra,mel,phone,word,all_base}.png` | figures (see `05_results.md`) |
| `results_v0_superseded/` | revision-1 results (old layer-0 definition and weighting), kept for the record only |

## 4. Runtimes
One worker per variant, 6 BLAS threads each, 24 CPU cores in total.

| Experiment | Time per variant |
|---|---|
| phone | 2.5–3 min |
| word | 8 min |
| mel | 18 min |
| intra | **118 min**: both views are 768-d, so 36 ε pairs × 108 runs, each with a 768-column QR on ~18k test frames |

Wall-clock time for the complete pipeline: about 2.5 h (15 min extraction + about 2.3 h CCA).
*For the large models (24 layers, 1024-d), expect intra/mel to take about 3–4× longer. A smaller ε grid for intra would be a reasonable saving (see §5).*

## 5. Regulariser check
ε is relative to the mean eigenvalue of each covariance. Grid: {1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1}.
- **Intra:** ε_x = 1 (the grid top) was picked in most runs. **Word:** ε_y = 1 was picked in most runs.
- To check that the grid edge was not hiding a better value, ε was extended to 3, 10, and 100 on one representative run each.

| Run | ε = 0.01 | 0.1 | **1** | 3 | 10 | 100 |
|---|---|---|---|---|---|---|
| intra, W2V2 T6 (dev) | 0.270 | 0.279 | **0.290** | 0.289 | 0.287 | 0.285 |
| word, HuBERT T9 (dev) | 0.6627 | 0.6634 | **0.6641** | 0.6635 | 0.6630 | 0.6626 |

The dev score peaks at ε = 1 and is very flat around it (±0.003). The reported numbers do not depend on the grid edge.

## 6. Run history
| Rev | What changed | Outcome |
|---|---|---|
| 1 | first full run: layer 0 = raw CNN output; PWCCA weights on X; random folds | phone/word matched the paper. Rand-init intra was flat at about 0.48, while the paper shows about 0.95 → 0.78. Runs were stopped part-way and archived in `results_v0_superseded/`. |
| **2** | layer 0 = transformer input; Morcos weights on the smaller view; stratified folds; ε grid {1e-8 … 1} (see docs 02 and 03) | **final**: all four figures follow the paper (see `05_results.md`) |
