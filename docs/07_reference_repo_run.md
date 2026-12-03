# Step 7 — Official Repository Run (checklist §1 and cross-checks for §2, §4–6)

**Status:** setup DONE; prep / extraction / CCA in progress. Results are added in §6.
**Purpose:** run the authors' own code (`ankitapasad/layerwise-analysis`) on the same two base models. This gives (a) the *prescribed* sample sets and scores, and (b) an independent check of our from-scratch implementation in `layerwise_cca/`.

## 1. Repository, packages, environment (§1.1–1.8)
| Item | Value |
|---|---|
| Repo | `sal_project_experiments/reference/layerwise-analysis`, commit **`c030f2aa`** (2024-10-18). Read: `README.md`, `examples/recipe.sh`, `examples/README.md`, `scripts/*.sh`, `codes/{prepare,tools}/*.py`, `modellib_addons/README.md` |
| `requirements.txt` | `librosa==0.9.1`, `tqdm==4.60.0`, `fire==0.4.0`, `praat-textgrids==1.3.1`, all installed at exactly these versions |
| Dedicated env | **`layerwise-ref`**, cloned from `puneeth-experiments` (Python 3.11.16, torch 2.14.0+cu130; the RTX PRO 4000 Blackwell, sm_120, needs torch ≥ 2.7, so the 2022-era torch cannot be used), plus the requirements above and `setuptools<81` (librosa 0.9.1 imports `pkg_resources`). Full freeze: `environment/pip_freeze_layerwise-ref.txt` |
| Model package | fairseq checked out at the **prescribed commit `0b54d9f`** in `reference/pckg/fairseq` (separate from `src/fairseq`, so the main pipeline is untouched). Used via `PYTHONPATH`. |
| `modellib_addons` patches | `fairseq_addons/.../wav2vec2.py` and `.../hubert.py` copied over the originals, as the README instructs |
| Extra compatibility patches (no behaviour change) | (1) Python-3.11 dataclass `default_factory` fixes, the same diff as in `src/fairseq`; (2) `torch.load(..., weights_only=False)` for torch ≥ 2.6, ported from fairseq #5611; (3) the omegaconf ≥ 2.2 `is_primitive_type` rename, ported from later fairseq; (4) `randominit_small` added to the repo's `LAYER_CNT` table (the repo supports `randominit` loading but has no layer-count entry for it). All diffs: `environment/patches/reference_fairseq_0b54d9f_py311_and_modellib_addons.diff` |
| Checkpoints | `reference/ckpts/{wav2vec_small,hubert_small,randominit_small}.pt` are symlinks to the same files in `models/fairseq/` (SHA-256 in `environment/checkpoint_sha256.txt`). The repo's rand-init builds `Wav2Vec2Model(cfg)` from the W2V2 config. |
| Load check (§1.7) | all three load through the repo's `ModelLoader` with 12 transformer layers and `normalize=False` |

## 2. Data and alignments (§2.2)
- The **prescribed alignments** are Lugosch et al.'s Montreal Forced Aligner alignments from Zenodo record 2619474, `librispeech_alignments.zip`: 623,023,332 bytes, **MD5 verified** `2bab567d…`. They were unzipped to `reference/data/alignments/<split>/`.
- `read_librispeech_alignments.py` converts them to JSON for dev-clean and for the three train splits. The train splits are needed only to build `phone.lst` / `word.lst` by **train-set frequency**: the reference's 500-word vocabulary is the 500 most frequent *training* words. No train audio is needed for that.
- **Comparison with our MFA alignments on dev-clean** (all 2,703 utterances on both sides):

| Unit | Identical label sequence | Boundary agreement on those utterances |
|---|---|---|
| word | 2,535 / 2,703 utterances | \|Δstart\| median 10 ms, mean 14.9 ms; 83% ≤ 20 ms, 94% ≤ 40 ms; \|Δend\| mean 12.5 ms |
| phone | 839 / 2,703 (pronunciation dictionaries differ) | \|Δstart\| median 10 ms, mean 10.0 ms; 92% ≤ 20 ms; \|Δend\| mean 9.4 ms |

  The official alignments contain 177 `<unk>` word tokens. Our MFA instead aligned those words with G2P pronunciations: 103 OOV types, 167 tokens, 0 `spn` (see `01_data_preparation.md`). Mean boundary differences are below one 20 ms model frame.

## 3. Pipeline (driver `reference/run_reference_base.sh`)
It follows `examples/recipe.sh` and the README commands, for dev-clean and sample sets 1–3:

| Stage | Commands | Notes |
|---|---|---|
| `prep` | `read_librispeech_alignments.py read save_data` (dev-clean + train splits) → `create_librispeech_data_samples.sh` (frame / phone / word × samples 1–3) → `save_embeddings.sh one-hot` | |
| `extract` | `extract_rep.sh` for local + contextualized frame features and phone / word segments, for `wav2vec_small`, `hubert_small`, `randominit_small` | also writes the fbanks |
| `cca` | `get_cca_scores.sh` for `cca_phone`, `cca_word`, `cca_mel`, `cca_intra` | CPU; 25 ε pairs × 3 trials per layer, covariance recomputed per pair |

## 4. Prescribed protocol details found in the code (and adopted in our revision 3)
| Detail | Reference code | Our rev 2 | Our rev 3 |
|---|---|---|---|
| Phone samples (dev) | `min(200, n)` per phone (`create_data_samples.py`) | 180 | **200** |
| Word samples (dev) | `min(15, n)` for the top-500 **train-frequency** words | 14, top-500 dev words | **15** (vocabulary: see §6) |
| Segment → frames | `floor(start/20ms) … ceil(end/20ms)-1` | frame centres in segment | **same as reference** |
| Phone pooling | mean over the **middle third** (`offset=True`) | whole segment | **middle third** |
| Word pooling | mean over the whole segment | same | same |
| Mel | librosa 0.9.1: peak-normalise, pre-emph 0.97, n_fft 2048, win 400, hop 160, fmin 50, magnitude → dB(top 80) → /80+1 | torchaudio power-mel, 25/20 ms | **identical (librosa 0.9.1)** |
| Mel ↔ CNN C1–C6 | CNN outputs box-filtered onto the 10 ms grid, kernel/stride (79,32), (39,16), (19,8), (9,4), (4,2), (2,1) | pooled to 20 ms | **same as reference** |
| Mel ↔ C7 / T1–T12 | every other 10 ms mel frame | 20 ms mel | **same as reference** |
| Layer 0 | transformer input (`layer_results[0]`) | same (since rev 2) | same |
| PWCCA weights | smaller view, Morcos projection | same (since rev 2) | same |
| Trials | 3 disjoint (dev, test) pairs out of 10 splits | 3 sets × 3 splits | same |
| ε | 25 pairs from {1e-11 … 1e-5}, covariance scaled by max entry | 6×6 grid, scaled by mean eigenvalue | unchanged (documented deviation) |
| Frame splits | random per frame | per utterance | unchanged (documented deviation) |

Edge case: in 23 of 261,379 MFA segments, all at utterance ends, the reference rule would index past the last frame and raise an error. Ours clips to the last frame (`tests/test_features.py`).

## 5. Run log
- 2026-10-28:
  - prep done;
  - extraction hit a bash `$10` argument bug in `extract_rep.sh` (fixed: `${10}`);
  - TF32 broke the repo's fp32 sanity check (fixed: `NVIDIA_TF32_OVERRIDE=0`);
  - a CUDA OOM from sharing the GPU with two downstream workers (fixed: the extract stage became resumable);
  - writing ~12 GB per sample set to NTFS `/mnt/storage` blocked the disk for other users.
- 2026-10-29: `$save_dir_pth` moved to `/home/spl-domain/puneeth_fastdata/reference_save` (NVMe, approved); extraction restarted from scratch there.

## 6. Results and comparison with our implementation
Base models complete (all 36 score files); wav2vec_vox 11/12, hubert_large running. The layer-wise comparison is in `10_final_report.md` §6.
- 2026-10-30: two parallel workers collided on wav2vec_vox sample 2 intra (re-run alone); HuBERT-large hit a second omegaconf `is_primitive_type` site in `checkpoint_utils.load_checkpoint_to_cpu` (patched with `omegaconf_no_object_check`, as in later fairseq); base raw dumps (156 GB) deleted after scoring to free the NVMe disk (approved).
- 2026-12-03: `reference/save/wav2vec_small` raw dumps (35 GB) deleted to free the full disk (approved); all scores are in `reference/layerwise-analysis/logs/`; regenerate with `run_reference_base.sh extract` if needed.
