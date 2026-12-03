# Layer-wise analysis of self-supervised speech models: replication and noise study

Replication of Pasad, Shi & Livescu, *Comparative layer-wise analysis of self-supervised speech models*
(ICASSP 2023, [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)), with an extension to noisy speech.

*Repaka Doshik Rahul (2026701035) · Iska Puneeth Abhishek (2026701051)*

The work has two parts:

- **Layer-wise CCA.** We measure how much each layer of wav2vec2 and HuBERT (base and large) shares with phones,
  words and the mel spectrogram.
- **Probes.** We train a probe on single frozen layers for phone recognition (PR), ASR and SLURP intent.

We then repeat both parts with white noise at 20, 10, 5 and 0 dB SNR.

```mermaid
flowchart LR
    A["LibriSpeech / SLURP<br/>clean or + white noise"] --> M["Frozen wav2vec2 / HuBERT"]
    M --> L["Features of every layer"]
    L --> C["Layer-wise CCA<br/>phone · word · mel"]
    L --> D["Probe per layer<br/>PR · ASR · intent"]
    C --> R{"Does CCA predict<br/>the best layer?"}
    D --> R
```

## Key results

In this figure, the grey band is the paper, the orange dashed line is the authors' code and the blue line is ours.
Our peak layers match the paper's in 14 of the 16 curves.

![Paper vs authors' code vs ours](paper/paper_vs_ours.png)

The next figure shows the best-layer phone error rate under noise. The probes trained on frozen layers degrade
quickly. Fine-tuning the layers below the probe under noise keeps the 0 dB PER at about 12%.

![Best-layer PER vs SNR](downstream/summary/noise_ft/best_layer.png)

All numbers are in `downstream/summary/`, `layerwise_cca/results/` and `paper/compare_*.csv`. The full report is
`docs/10_final_report.md`.

## Environment setup

This was tested on Linux with Python 3.11.16, torch 2.14 and CUDA 13.

```bash
conda create -n s3prl-downstream python=3.11.16 && conda activate s3prl-downstream
pip install -r requirements.txt
bash scripts/setup_third_party.sh                 # s3prl, fairseq and the authors' code at pinned commits + our patches
pip install -e src/fairseq && pip install -e downstream/s3prl

export SAL_FAST=/data/sal_fast                     # LibriSpeech/, SLURP/, models/, run outputs
export SAL_DATASET=/data/sal_final_dataset         # alignments + noisy dev-clean (from the test set)
export SAL_CONDA=$(conda info --base)
bash scripts/download_models.sh                    # pretrained wav2vec2 / HuBERT, sha256-checked
```

Notes:

- **Conda environments.** The scripts call environments named `s3prl-downstream`, `puneeth-experiments` and
  `layerwise-ref`. The exact package lists are in `environment/`. `puneeth-experiments` is the same as
  `s3prl-downstream`.
- **Data.** Unpack the test set as described in `test_set/README.md`. Training also needs LibriSpeech
  train-clean-100 and SLURP train/dev.
- **Paths.** The scripts keep the absolute paths of our servers. `scripts/with_paths.sh` (which needs
  `bubblewrap`) maps those paths onto your folders, and the commands below call it for you.

## Training

```bash
bash scripts/train/run_cca.sh base                 # layer-wise CCA, base models (also: large | noise | reference)
bash scripts/train/train_probe.sh prepare          # once
bash scripts/train/train_probe.sh pr hubert_large 24          # TASK MODEL LAYER   (TASK: pr | asr | slurp_scenario | slurp_action)
bash scripts/train/train_probe.sh pr hubert_base 12 _ftmc     # fine-tune the layers below the probe, under noise
```

## Inference

```bash
bash scripts/inference/evaluate_probe.sh checkpoints/pr/hubert_large/layer_24/dev-best.ckpt test        # clean
bash scripts/inference/evaluate_probe.sh checkpoints/pr/hubert_large/layer_24/dev-best.ckpt test 10     # 10 dB white noise
```

Use the split `test-clean` for ASR checkpoints. We re-ran inference from a fresh clone, and it reproduced the
recorded scores exactly.

## Evaluation

```bash
bash scripts/evaluation/make_all_tables.sh
```

This script rebuilds every table and figure from the result files in the repository; it needs no GPU or data.
Its outputs are:

- the CCA curves;
- the downstream tables;
- the CCA vs task correlations;
- the noise analyses;
- the comparison with the paper.

## Checkpoints and test set

- **Checkpoints:** the small best probes are in `checkpoints/`. The ASR and noise-fine-tuned models are on Drive.
  Scores and SHA-256 checksums are in `checkpoints/README.md`.
- **Test set (Google Drive, public):** [https://drive.google.com/drive/folders/1fOo0WaEKvVsaxkT376w2-PY5IFP8BG3p?usp=sharing](https://drive.google.com/drive/folders/1fOo0WaEKvVsaxkT376w2-PY5IFP8BG3p?usp=sharing). The contents are listed in `test_set/README.md`.

## Credits

- Method and reference code: [Pasad et al.](https://github.com/ankitapasad/layerwise-analysis)
- Toolkits: s3prl and fairseq.
- Data: LibriSpeech and SLURP (both CC BY 4.0

# Layer-wise analysis of self-supervised speech models: replication and noise study

Replication of Pasad, Shi & Livescu, *Comparative layer-wise analysis of self-supervised speech models*
(ICASSP 2023, [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)), with an extension to noisy speech.

*Repaka Doshik Rahul (2026701035) · Iska Puneeth Abhishek (2026701051)*

The work has two parts:

- **Layer-wise CCA.** We measure how much each layer of wav2vec2 and HuBERT (base and large) shares with phones,
  words and the mel spectrogram.
- **Probes.** We train a probe on single frozen layers for phone recognition (PR), ASR and SLURP intent.

We then repeat both parts with white noise at 20, 10, 5 and 0 dB SNR.

```mermaid
flowchart LR
    A["LibriSpeech / SLURP<br/>clean or + white noise"] --> M["Frozen wav2vec2 / HuBERT"]
    M --> L["Features of every layer"]
    L --> C["Layer-wise CCA<br/>phone · word · mel"]
    L --> D["Probe per layer<br/>PR · ASR · intent"]
    C --> R{"Does CCA predict<br/>the best layer?"}
    D --> R
```

## Key results

In this figure, the grey band is the paper, the orange dashed line is the authors' code and the blue line is ours.
Our peak layers match the paper's in 14 of the 16 curves.

![Paper vs authors' code vs ours](paper/paper_vs_ours.png)

The next figure shows the best-layer phone error rate under noise. The probes trained on frozen layers degrade
quickly. Fine-tuning the layers below the probe under noise keeps the 0 dB PER at about 12%.

![Best-layer PER vs SNR](downstream/summary/noise_ft/best_layer.png)

All numbers are in `downstream/summary/`, `layerwise_cca/results/` and `paper/compare_*.csv`. The full report is
`docs/10_final_report.md`.

## Environment setup

This was tested on Linux with Python 3.11.16, torch 2.14 and CUDA 13.

```bash
conda create -n s3prl-downstream python=3.11.16 && conda activate s3prl-downstream
pip install -r requirements.txt
bash scripts/setup_third_party.sh                 # s3prl, fairseq and the authors' code at pinned commits + our patches
pip install -e src/fairseq && pip install -e downstream/s3prl

export SAL_FAST=/data/sal_fast                     # LibriSpeech/, SLURP/, models/, run outputs
export SAL_DATASET=/data/sal_final_dataset         # alignments + noisy dev-clean (from the test set)
export SAL_CONDA=$(conda info --base)
bash scripts/download_models.sh                    # pretrained wav2vec2 / HuBERT, sha256-checked
```

Notes:

- **Conda environments.** The scripts call environments named `s3prl-downstream`, `puneeth-experiments` and
  `layerwise-ref`. The exact package lists are in `environment/`. `puneeth-experiments` is the same as
  `s3prl-downstream`.
- **Data.** Unpack the test set as described in `test_set/README.md`. Training also needs LibriSpeech
  train-clean-100 and SLURP train/dev.
- **Paths.** The scripts keep the absolute paths of our servers. `scripts/with_paths.sh` (which needs
  `bubblewrap`) maps those paths onto your folders, and the commands below call it for you.

## Training

```bash
bash scripts/train/run_cca.sh base                 # layer-wise CCA, base models (also: large | noise | reference)
bash scripts/train/train_probe.sh prepare          # once
bash scripts/train/train_probe.sh pr hubert_large 24          # TASK MODEL LAYER   (TASK: pr | asr | slurp_scenario | slurp_action)
bash scripts/train/train_probe.sh pr hubert_base 12 _ftmc     # fine-tune the layers below the probe, under noise
```

## Inference

```bash
bash scripts/inference/evaluate_probe.sh checkpoints/pr/hubert_large/layer_24/dev-best.ckpt test        # clean
bash scripts/inference/evaluate_probe.sh checkpoints/pr/hubert_large/layer_24/dev-best.ckpt test 10     # 10 dB white noise
```

Use the split `test-clean` for ASR checkpoints. We re-ran inference from a fresh clone, and it reproduced the
recorded scores exactly.

## Evaluation

```bash
bash scripts/evaluation/make_all_tables.sh
```

This script rebuilds every table and figure from the result files in the repository; it needs no GPU or data.
Its outputs are:

- the CCA curves;
- the downstream tables;
- the CCA vs task correlations;
- the noise analyses;
- the comparison with the paper.

## Checkpoints and test set

- **Presentation:** [project slides](https://docs.google.com/presentation/d/1ETUxzZBAkCkWqpdgFpvfUUzsAFiPPi8E/edit?usp=sharing&ouid=101606290131283831786&rtpof=true&sd=true).
- **Checkpoints:** the small best probes are in `checkpoints/`. The ASR and noise-fine-tuned models are on
  [Google Drive](https://drive.google.com/drive/folders/1fOo0WaEKvVsaxkT376w2-PY5IFP8BG3p?usp=sharing).
  Scores and SHA-256 checksums are in `checkpoints/README.md`.
- **Test set (Google Drive, public):** https://drive.google.com/drive/folders/1322kX0ATQfraQBCImzXQuSoCosSyzfUy?usp=drive_link. The contents are listed in `test_set/README.md`.

## Credits

- Method and reference code: [Pasad et al.](https://github.com/ankitapasad/layerwise-analysis)
- Toolkits: s3prl and fairseq.
- Data: LibriSpeech and SLURP (both CC BY 4.0).
