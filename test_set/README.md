# Test set

**Google Drive (public): <PASTE_DRIVE_LINK_HERE>**

The Drive folder holds the evaluation data exactly as used, plus the large checkpoints (`checkpoints/`, see
`../checkpoints/README.md`). Check every file with `sha256sum -c SHA256SUMS` in the folder.

| File | Size | Used for | Contents |
|---|---|---|---|
| `librispeech_dev-clean.tar` | 362 MB | layer-wise CCA (all 2,703 utterances) | `LibriSpeech/dev-clean` + LibriSpeech licence/readme |
| `mfa_alignments_dev-clean.tar.gz` | 7 MB | CCA phone / word segments | `sal_final_dataset/mfa_output`: Montreal Forced Aligner TextGrids, `phone_boundaries.csv`, `word_boundaries.csv` |
| `dev-clean_awgn_snr{20,10,5,0}dB.tar` | 4 × 1.24 GB | CCA under noise | `sal_final_dataset/simulation_runs/dev_clean_full/awgn/snr_*_db/*.wav`: dev-clean with additive white Gaussian noise (SNR over the whole utterance) |
| `librispeech_test-clean.tar` | 370 MB | PR and ASR test | `LibriSpeech/test-clean` (2,620 utterances) |
| `slurp_test.tar` | 713 MB | SLURP intent test | the 13,078 test recordings (`SLURP/slurp_real/`) + `SLURP/slurp_repo/dataset/slurp/test.jsonl` |

For the downstream noise tests, no noisy copies are needed: the noise is added on the fly with a fixed seed
(`S3PRL_EVAL_AWGN_SNR`, `S3PRL_EVAL_AWGN_SEED=1337`), so the same noise is drawn every time.

## Where to unpack

```bash
mkdir -p $SAL_FAST $SAL_DATASET
tar -xf librispeech_dev-clean.tar  -C $SAL_FAST        # -> $SAL_FAST/LibriSpeech/dev-clean
tar -xf librispeech_test-clean.tar -C $SAL_FAST        # -> $SAL_FAST/LibriSpeech/test-clean
tar -xf slurp_test.tar             -C $SAL_FAST        # -> $SAL_FAST/SLURP/...
tar -xzf mfa_alignments_dev-clean.tar.gz -C $(dirname $SAL_DATASET)   # -> $SAL_DATASET/mfa_output (folder name sal_final_dataset)
for s in 20 10 5 0; do tar -xf dev-clean_awgn_snr${s}dB.tar -C $(dirname $SAL_DATASET); done
```
The archives that start with `sal_final_dataset/` expect `SAL_DATASET` to end in `sal_final_dataset`.

## Also in this repository
- `layerwise_cca/data/samples/`: the exact CCA sample sets (frame, phone and word segments; 3 sets each, with folds), so the
  CCA uses the same segments as ours.
- `docs/db_sample.png` and `docs/make_db_sample_figs.py`: an example utterance, clean and at each SNR.

## Training data (not in the Drive folder; public downloads)
- LibriSpeech `train-clean-100` (PR and ASR probes): https://www.openslr.org/12
- SLURP train / dev audio and text (intent probes): https://github.com/pswietojanski/slurp

## Licences
LibriSpeech: CC BY 4.0 (Panayotov et al., 2015). SLURP: CC BY 4.0 (Bastianelli et al., 2020). Redistributed
unchanged except for the added noise.
