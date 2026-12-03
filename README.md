# Layer-wise analysis of self-supervised speech models: replication and noise study

Replication of **Pasad, Shi & Livescu, "Comparative layer-wise analysis of self-supervised speech models"**
(ICASSP 2023, [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)), plus our extension to noisy speech.

*Repaka Doshik Rahul (2026701035) · Iska Puneeth Abhishek (2026701051)*

**What we do**
1. **Layer-wise CCA.** For every layer of wav2vec2-base/large and HuBERT-base/large, we measure how much it shares
   with phones, words and the mel spectrogram (projection-weighted CCA, LibriSpeech dev-clean). We wrote our own
   implementation and checked it against the authors' released code.
2. **Downstream probes.** We train SUPERB-style probes on a single frozen layer: phone recognition (PR), ASR, and
   SLURP intent. Then we test whether CCA predicts the best layer.
3. **Noise (our extension).** We repeat 1 and 2 with white noise at 20/10/5/0 dB SNR, and we fine-tune the layers
   below the probe under noise.

## Main results (raw values)

**CCA at the paper's peak layer** (paper / authors' code run by us / our code):

| Model | CCA-phone | CCA-word |
|---|---|---|
| wav2vec2-base | L9: 0.803 / 0.800 / 0.832 | L7: 0.663 / 0.649 / 0.646 |
| HuBERT-base | L11: 0.842 / 0.836 / 0.875 | L9: 0.667 / 0.664 / 0.663 |
| wav2vec2-large | L15: 0.759 / 0.760 / 0.799 | L12: 0.581 / 0.575 / 0.575 |
| HuBERT-large | L24: 0.837 / 0.836 / 0.875 | L21: 0.697 / 0.696 / 0.693 |

**Best single layer per task** (paper / ours). PER and WER in %, lower is better; SLURP is accuracy in %:

| Task | wav2vec2-base | HuBERT-base | wav2vec2-large | HuBERT-large |
|---|---|---|---|---|
| ASR WER | L9 5.86 / L9 7.10 | L10 5.88 / L10 7.06 | L15 3.94 / L15 4.66 | L21 3.48 / L21 4.13 |
| PR PER | L8 6.82 / L9 7.52 | L10 5.84 / L10 6.70 | L15 4.83 / L16 8.65 | L22 3.37 / L24 4.87 |
| SLURP scenario acc | L8 47.38 / L7 34.72 | L9 62.51 / L9 57.76 | L12 65.63 / L12 63.82 | L20 68.82 / L20 66.69 |

Our probes train for fewer steps than SUPERB (PR 5k, ASR 15k, SLURP 15k, against 100k/200k/200k) to fit the
compute budget (`docs/08_downstream.md`).

**Noise: PR PER (%) at clean / 10 dB / 0 dB, frozen probe vs layers fine-tuned under noise (layer 12):**

| | wav2vec2-base | HuBERT-base |
|---|---|---|
| Frozen, probe trained on clean audio | 7.9 / 28.4 / 81.3 | 6.7 / 17.6 / 63.6 |
| Fine-tuned under noise | 2.3 / 3.8 / 12.8 | 2.3 / 3.5 / 11.6 |

Full results and discussion: `docs/10_final_report.md`, `docs/11_noise.md`, `docs/12_paper_comparison.md`,
`docs/13_noise_finetuning.md`. Result tables: `layerwise_cca/results/`, `downstream/summary/`, `paper/compare_*.csv`.

## Repository layout

| Path | Contents |
|---|---|
| `layerwise_cca/` | our CCA code: `lwcca/` (feature extraction with fairseq hooks, PWCCA in NumPy and PyTorch), `scripts/01–04` (sample → extract → CCA → plot), `configs/`, `tests/`, the exact sample sets (`data/samples/`) and all CCA results (`results/`) |
| `downstream/` | probe training and testing drivers (`run_downstream_base.sh`, `run_noise_eval.sh`), analysis scripts (`summarize.py`, `noise_analysis.py`, `noise_ft_analysis.py`, `layer_weights.py`, `plot_summary.py`), per-run results (`results*/`: metrics, configs, test logs) and summary tables and figures (`summary/`) |
| `patches/` | our changes to s3prl v0.4.17 (noise at train and test time, layer truncation for fine-tuning, the SLURP task, Python 3.11 / torch 2.x fixes) and to fairseq; applied by `scripts/setup_third_party.sh` |
| `reference/` | how we ran the authors' code (`run_reference_base.sh`) and its results on our server (`authors_code_results/`) |
| `paper/` | values read from the paper's PDF figures, and the comparison with ours |
| `scripts/` | entry points: setup, `train/`, `inference/`, `evaluation/`, plus `with_paths.sh` and `strip_checkpoint.py` |
| `checkpoints/` | best probe checkpoints (small ones here; large ones on Google Drive), with scores and SHA-256 |
| `test_set/` | the Google Drive link for the test data and what each file holds |
| `pipelines/` | the exact driver scripts that chained the runs on our servers (kept as the record of what ran) |
| `environment/` | exact package versions of the three environments, hardware, source commits, model checksums |
| `docs/` | step-by-step documentation, `00_PLAN.md` to `14_server_runbook.md` |

## 1. Environment setup

Tested on Linux with Python 3.11.16, torch 2.14 (CUDA 13), on an NVIDIA RTX PRO 4000 (24 GB) and an RTX 5070 (12 GB).

```bash
# 1. Python environment. We used three conda envs; one env from requirements.txt runs everything except the
#    authors' code. The driver scripts call the envs by name, so create (or symlink) all three:
conda create -n s3prl-downstream python=3.11.16 && conda activate s3prl-downstream
pip install -r requirements.txt
#    puneeth-experiments: same as s3prl-downstream (environment/pip_freeze_puneeth-experiments.txt)
#    layerwise-ref:       only for the authors' code (environment/pip_freeze_layerwise-ref.txt)

# 2. Third-party code at the exact commits, with our patches (s3prl, fairseq, the authors' repo)
bash scripts/setup_third_party.sh
pip install -e src/fairseq && pip install -e downstream/s3prl

# 3. Data: unpack the Google Drive test set (test_set/README.md). For training, also get
#    LibriSpeech train-clean-100 and SLURP train/dev (links in test_set/README.md).
export SAL_FAST=/data/sal_fast              # LibriSpeech/, SLURP/, models/, run outputs
export SAL_DATASET=/data/sal_final_dataset  # mfa_output/, simulation_runs/ (noisy dev-clean)
export SAL_CONDA=$(conda info --base)       # contains envs/{s3prl-downstream,puneeth-experiments,layerwise-ref}

# 4. Pretrained models (public fairseq releases), sha256-checked, plus their s3prl conversions
SAL_FAST=$SAL_FAST bash scripts/download_models.sh
```

**About paths.** The experiment scripts are kept exactly as they ran, and they use the absolute paths of our
servers (`/mnt/storage/puneeth/...`, `/home/spl-domain/...`). `scripts/with_paths.sh` maps those paths onto your
folders without root (it uses `bubblewrap`). The train, inference and evaluation entry points below call it for
you. This is also how we re-ran everything on our second server.

## 2. Training

```bash
# Layer-wise CCA (fits CCA per layer; extracts features on the GPU, then CCA on the CPU)
bash scripts/train/run_cca.sh base        # wav2vec2/HuBERT base + random-init
bash scripts/train/run_cca.sh large       # wav2vec2/HuBERT large
bash scripts/train/run_cca.sh noise       # the same on dev-clean with white noise at 20/10/5/0 dB
bash scripts/train/run_cca.sh reference   # the authors' code, for the cross-check

# Probes on one frozen layer (train on dev-best selection, then test)
bash scripts/train/train_probe.sh prepare                       # once: ASR length buckets
bash scripts/train/train_probe.sh pr hubert_large 24            # TASK MODEL LAYER
bash scripts/train/train_probe.sh asr wav2vec2_large 15
bash scripts/train/train_probe.sh slurp_scenario hubert_base 9
# Noise experiment (docs/13): probe trained under noise, or the layers below it fine-tuned under noise
bash scripts/train/train_probe.sh pr hubert_base 12 _mc         # frozen, probe trained on clean+20/10/5/0 dB
bash scripts/train/train_probe.sh pr hubert_base 12 _ftmc       # layers 1-12 fine-tuned + probe, under noise
```
Each run writes its checkpoints to `$SAL_FAST/downstream_runs/<task>/<model>/layer_<n>[variant]/` and its metric to
`downstream/results/.../test_result.txt`. Runs that already have a result are skipped. The full queues we ran are
in `pipelines/` (for example, `run_cair_noise_ft.sh` is the whole noise fine-tuning experiment).

## 3. Inference

```bash
# A probe on its test set, clean or with white noise (SNR in dB; noise is drawn with seed 1337)
bash scripts/inference/evaluate_probe.sh checkpoints/pr/hubert_large/layer_24/dev-best.ckpt test
bash scripts/inference/evaluate_probe.sh checkpoints/slurp_scenario/hubert_large/layer_20/dev-best.ckpt test 10
bash scripts/inference/evaluate_probe.sh /path/to/drive/checkpoints/asr/hubert_large/layer_21/dev-clean-best.eval.ckpt test-clean
# Every finished probe at 20/10/5/0 dB, as in the noise results
bash scripts/inference/evaluate_noise_all.sh
```

**Checked before release:** we cloned this repository into a fresh folder, ran `setup_third_party.sh`, and
re-ran inference through these scripts. The results matched the recorded ones to every printed digit:
- `pr/hubert_base/layer_10_rep` (clean): PER 0.06680272759645178.
- The noise-fine-tuned `pr/hubert_base/layer_12_ftmc` evaluation copy at 10 dB: PER 0.03515261678120233.

The rebuilt s3prl, the authors' code and their fairseq are file-for-file identical to the trees that produced
our results.

## 4. Evaluation (tables, correlations, figures)

```bash
bash scripts/evaluation/make_all_tables.sh
```
This rebuilds every table and figure from the result files in this repository; no GPU or data is needed:
- CCA curves per layer;
- downstream tables;
- Spearman correlation between CCA and task score (paper Fig. 5);
- CCA-word vs task score and best layer vs all layers (Figs. 6–7);
- the noise analyses;
- the comparison with the paper and with the authors' code (`paper/compare_*.csv`, `paper/paper_vs_ours.png`).

Metrics: PER and WER from s3prl (edit distance, no language model). Accuracy is SLURP scenario/action
classification. CCA is mean PWCCA over 3 sample sets × 3 splits, with the regulariser chosen on the dev fold.

## Checkpoints and test set
- **Checkpoints:** `checkpoints/README.md`. The best probes are in this repo; ASR and the noise-fine-tuned
  models are on Drive. All of them have SHA-256 checksums.
- **Test set (Google Drive, public):** <PASTE_DRIVE_LINK_HERE>. Contents and unpacking: `test_set/README.md`.

## Differences from the paper (documented)
- Fewer probe training steps (see above). Our downstream scores are therefore lower in absolute terms.
- Alignments are from the Montreal Forced Aligner (our run) and phones use the 39-phone set.
- Our CCA folds split by utterance, which lowers mel CCA (ours 0.65–0.71 vs paper 0.75–0.79). The regulariser is
  scaled to the covariance, which raises phone CCA slightly. Peak layers agree in 14 of the 16 curves; the
  2 that differ are near-ties in the paper itself.

Details: `docs/10_final_report.md` and `docs/12_paper_comparison.md`.

## Credits
- Method and reference code: Pasad, Shi & Livescu (https://github.com/ankitapasad/layerwise-analysis).
- Probing toolkit: s3prl. Models: fairseq wav2vec 2.0 and HuBERT.
- Data: LibriSpeech and SLURP, both CC BY 4.0.
