# Layer-wise CCA analysis: documentation index

Replication of Pasad, Shi & Livescu (ICASSP 2023, arXiv:2211.03929). Code is in `../layerwise_cca/`.
**Start with [10_final_report.md](10_final_report.md).** Moving to another server: [14_server_runbook.md](14_server_runbook.md).

| Doc | Step | Status |
|---|---|---|
| [00_PLAN.md](00_PLAN.md) | plan, audit of existing directories, design choices, decisions | phase 1 complete |
| [01_data_preparation.md](01_data_preparation.md) | MFA → 39 phones / 500 words; 3 sample sets × 3 splits | done |
| [02_feature_extraction.md](02_feature_extraction.md) | fairseq hooks, frame grid, mean pooling, HDF5 layout | done |
| [03_pwcca_implementation.md](03_pwcca_implementation.md) | regularised CCA + PWCCA maths, unit tests, revisions | done |
| [04_experiments.md](04_experiments.md) | commands, outputs, runtimes, ε check | done |
| [05_results.md](05_results.md) | figures, tables, comparison with the paper, next steps | done |
| [06_model_inventory.md](06_model_inventory.md) | the paper's 11 models; checkpoints in use | done |
| [07_reference_repo_run.md](07_reference_repo_run.md) | official repo run, cross-check of our implementation | base done; large in progress |
| [08_downstream.md](08_downstream.md) | SUPERB-style downstream tasks (PR, ASR, SLURP) | in progress |
| [09_large_models.md](09_large_models.md) | CCA/PWCCA for wav2vec2-large and HuBERT-large | done (ours) |
| [10_final_report.md](10_final_report.md) | **final report: summary, results, cross-check, deviations, reproduction** | 30 Oct 2026 |
| [11_noise.md](11_noise.md) | layer-wise CCA under AWGN noise (phase 3) | 8 Nov 2026 |
| [12_paper_comparison.md](12_paper_comparison.md) | all results vs the paper's figures; remaining gaps | 10 Nov 2026 |

Reproduce everything:
`conda activate puneeth-experiments && bash ../layerwise_cca/scripts/run_all_base.sh`
