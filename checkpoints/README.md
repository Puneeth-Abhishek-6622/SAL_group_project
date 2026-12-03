# Model checkpoints

The probes are trained on **frozen** layers of pretrained wav2vec 2.0 / HuBERT models (s3prl, SUPERB-style heads).
Each checkpoint below is the **dev-best** checkpoint of the best layer per model and task. "Dev-best" means the
checkpoint chosen on the dev set, which is the one we tested. Scores are on the test set, clean audio.
The full per-layer results for every run are in `downstream/results/` and `downstream/summary/`.

## In this repository (small probes, unchanged s3prl checkpoints)

| Task | Model | Layer | Test score | File |
|---|---|---|---|---|
| Phone recognition (PER %, LibriSpeech test-clean) | wav2vec2-large | 16 | 8.65 | `pr/wav2vec2_large/layer_16/dev-best.ckpt` |
| Phone recognition | HuBERT-large | 24 | 4.87 | `pr/hubert_large/layer_24/dev-best.ckpt` |
| Phone recognition | HuBERT-base | 10 | 6.68 (repeat run¹) | `pr/hubert_base/layer_10_rep/dev-best.ckpt` |
| Phone recognition | wav2vec2-base | 8 | 7.89 (repeat run¹) | `pr/wav2vec2_base/layer_8_rep/dev-best.ckpt` |
| Intent: scenario (acc %, SLURP test) | wav2vec2-base | 7 | 34.72 | `slurp_scenario/wav2vec2_base/layer_7/dev-best.ckpt` |
| Intent: scenario | wav2vec2-large | 12 | 63.82 | `slurp_scenario/wav2vec2_large/layer_12/dev-best.ckpt` |
| Intent: scenario | HuBERT-large | 20 | 66.69 | `slurp_scenario/hubert_large/layer_20/dev-best.ckpt` |
| Intent: action | HuBERT-large | 20 | 64.19 | `slurp_action/hubert_large/layer_20/dev-best.ckpt` |

## On Google Drive (too large for GitHub): `checkpoints/` in the Drive folder linked in `test_set/README.md`

These are evaluation-only copies. `scripts/strip_checkpoint.py` removed the optimizer state, which is read only
when training resumes. The model weights are unchanged.

| Task | Model | Layer | Test score | File | Size |
|---|---|---|---|---|---|
| ASR (WER %, test-clean) | HuBERT-base | 10 | 7.06 | `asr/hubert_base/layer_10/dev-clean-best.eval.ckpt` | 164 MB |
| ASR | wav2vec2-large | 15 | 4.66 | `asr/wav2vec2_large/layer_15/dev-clean-best.eval.ckpt` | 165 MB |
| ASR | HuBERT-large | 21 | 4.13 | `asr/hubert_large/layer_21/dev-clean-best.eval.ckpt` | 165 MB |
| PR, **fine-tuned under noise** (layers 1–12 + probe, trained on clean/20/10/5/0 dB) | wav2vec2-base | 12 | clean 2.33, 10 dB 3.79, 0 dB 12.78 | `pr/wav2vec2_base/layer_12_ftmc/dev-best.eval.ckpt` | 364 MB |
| same | HuBERT-base | 12 | clean 2.26, 10 dB 3.52, 0 dB 11.61 | `pr/hubert_base/layer_12_ftmc/dev-best.eval.ckpt` | 363 MB |

¹ Our best base-model PR layers are wav2vec2-base L9 (7.52) and HuBERT-base L10 (6.70). Their checkpoints were
not kept when the runs moved servers (only the result files were). The files above are from the repeat runs of
the noise experiment (`_rep`: the same probe on clean audio, batch 4 × 8 accumulation). For the same reason
there are no checkpoints for ASR wav2vec2-base L9 or SLURP-scenario HuBERT-base L9. Their results are in
`downstream/results/`.

**Pretrained upstream models** (not ours, public fairseq releases): `scripts/download_models.sh` downloads them
and checks them against `environment/checkpoint_sha256.txt`.

**Verify:** `sha256sum -c checkpoints/SHA256SUMS` (repo) and `sha256sum -c SHA256SUMS` (Drive folder).

**Inference:** `bash scripts/inference/evaluate_probe.sh checkpoints/pr/hubert_large/layer_24/dev-best.ckpt test`
(add an SNR such as `10` to test under white noise). See the main README.
