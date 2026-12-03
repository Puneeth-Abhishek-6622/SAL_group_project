# Step 9 — Large Models: CCA / PWCCA (paper Figs. 1–4, 24-layer panels)

**Status:** our pipeline done 2026-10-30; official code in progress (started 2026-10-29). Downstream runs are on hold until this step is done; your decision of 2026-10-29.

## 1. Models
| Ours | Reference key | Checkpoint (fairseq release) | Layers | Dim | Pre-training data |
|---|---|---|---|---|---|
| `wav2vec2_large` | `wav2vec_vox` | `wav2vec_vox_new.pt` (wav2vec 2.0 Large LV-60, not fine-tuned), 3,174,007,860 B | 7 CNN + 24 | 1024 | LibriLight 60k h |
| `hubert_large` | `hubert_large` | `hubert_large_ll60k.pt`, 3,799,512,571 B | 7 CNN + 24 | 1024 | LibriLight 60k h |

- Stored in `/home/spl-domain/puneeth_fastdata/models/` (NVMe). SHA-256 is printed in the download log and copied to `environment/checkpoint_sha256.txt` when the step finishes.
- No rand-init large variant: the paper's rand-init baselines use the small (base) architecture.

## 2. Differences from the base models, and how they are handled
- **Pre-LayerNorm transformer** (`layer_norm_first=True`) and **waveform normalisation** (`normalize=True`).
  - Layer 0 = transformer input without a LayerNorm.
  - Layer *l* = raw block output.
  - Both are exactly the reference code's `layer_results` (checked in `fairseq/models/wav2vec/wav2vec2.py` of the patched reference fairseq), and also what s3prl's `hidden_states` returns.
- **Hook check:** fairseq's final output is `LayerNorm(layer 24)` for pre-LN models. The extraction check now compares against `post_encoder(layer_L)` (`lwcca/models.py`) and must agree to < 1e-3.
- **Unchanged:** samples, folds, pooling, mel features and the ε grid are identical to the base revision-3 run, so base and large are directly comparable.

## 3. Pipelines
| | Command | Outputs |
|---|---|---|
| Ours | `bash layerwise_cca/scripts/run_all_large.sh` | `layerwise_cca/results/<exp>/{wav2vec2,hubert}_large*.csv`, `results/plots/*_large.png`, `all_large.png` |
| Reference code | `bash reference/run_reference_large.sh` (starts after the base reference CCA) | `reference/layerwise-analysis/logs/librispeech_{wav2vec_vox,hubert_large}/*.json` |

The reference code's raw layer dumps take about 75 GB per large model. They are deleted after that model's 12 score files exist, so the NVMe disk stays within budget. They can be regenerated with the `extract` stage.

## 4. Results
*(filled in when the runs finish)*

### GPU run of CCA-intra (added Thu 29 Oct, 20:25)
The CPU intra jobs (4 BLAS threads each) take ~430 s per layer, ~9 h per model. To use the idle GPU without
stopping them, `lwcca/pwcca_torch.py` ports the same float64 maths to PyTorch, and `03_run_cca.py` gained
`--device cuda --out-suffix _gpu`. Check on a finished layer (wav2vec2_large, set 0, layer 2): GPU 0.6780 vs
CPU 0.678, same eps choice; 150 s per layer alone, ~300 s per layer each with both models sharing the GPU
(FP64-bound). `scripts/run_intra_large_gpu.sh` runs both models (logs `logs/cca_intra_<v>_gpu.log`,
results `results/intra/<v>_gpu*.csv`). Whichever copy finishes first is used. Layers finished by both
copies serve as a CPU-vs-GPU consistency check, and the other copy is then stopped.

### Our pipeline, large models: results (finished Fri 30 Oct, 03:20)
CPU and GPU copies of CCA-intra agree on all 216 runs per model (max |diff| 6e-12), so the GPU port is
exact. `results/intra/<v>.csv` (CPU) is used and the `_gpu` files are kept as the check.
Mean PWCCA over 9 runs (plots: `results/plots/all_large.png`, `*_large.png`):

| exp | W2V2-large (LV-60) | HuBERT-large (LL-60k) |
|---|---|---|
| intra (vs layer 0) | 0.80 (T1) -> min 0.31 (T12-13) -> **0.62-0.63 at T22-24** (autoencoder-like rise) | 0.79 -> monotone fall to 0.22 (T20), 0.28 at T24 |
| mel | peak 0.71 at T1, 0.57 (T11-14), 0.61 at T24 | peak 0.72 at T1, falls to 0.47-0.50 |
| phone | 0.54 (T0), 0.80 at T15-16, 0.71 at T22-24 | 0.43 (T0), 0.84 (T14), **0.87 at T24** |
| word | peak 0.58 at T10, falls to 0.25 at T24 | peak 0.69 at T21, 0.63 at T24 |

These have the same shapes as the paper's large-model curves: wav2vec2's last layers turn back towards
the input and lose word content, while HuBERT keeps phone/word content up to its last layer.

### Second unattended batch (started Fri 30 Oct, 07:59): `run_unattended_2.sh`
* E: `reference/run_reference_cca_extra.sh` runs two extra CPU workers for the official CCA of
  `wav2vec_vox` (sample 3, and sample 2 in reverse order) next to the main loop in `run_reference_large.sh`.
* F: downstream queues resumed on the free GPU (full plan): worker 0 PR -> ASR, worker 1 SLURP-scenario -> action.
