# Model Inventory (checklist §3)

**Sources:**
- paper Sec. 2 and Figs. 1–4;
- reference code `codes/tools/tools_utils.py` (`LAYER_CNT`) and `modellib_addons/README.md`, at commit `c030f2a`.

## 1. The 11 models in the paper
| # | Paper name | Reference-code key | Layers (CNN + transformer) | Dim | Pre-training data | Package / patch | Status here |
|---|---|---|---|---|---|---|---|
| 1 | W2V2 (small) | `wav2vec_small` | 7 + 12 | 768 | LibriSpeech 960 h | fairseq @0b54d9f + `fairseq_addons` | **in scope, done** |
| 2 | HuBERT (small) | `hubert_small` | 7 + 12 | 768 | LibriSpeech 960 h | fairseq @0b54d9f + `fairseq_addons` | **in scope, done** |
| 3 | W2V2 (large) | `wav2vec_vox` | 7 + 24 | 1024 | LibriLight 60k h | fairseq | phase 2 (not downloaded) |
| 4 | HuBERT (large) | `hubert_large` | 7 + 24 | 1024 | LibriLight 60k h | fairseq | phase 2 (not downloaded) |
| 5 | WavLM (small) | `wavlm_small` | 7 + 12 | 768 | LibriSpeech 960 h | unilm @67afeed + `unilm_addons` | out of scope |
| 6 | WavLM (large) | `wavlm_large` | 7 + 24 | 1024 | 94k h (LibriLight, GigaSpeech, VoxPopuli) | unilm | out of scope |
| 7 | XLSR-53 | `xlsr53_56` | 7 + 24 | 1024 | 56k h, 53 languages | fairseq @ecea95c + `fairseq_xlsr_addons` | out of scope |
| 8 | AV-HuBERT (small) | `avhubert_small_lrs3(_vc2)` | linear + 12 | 768 | LRS3 (± VoxCeleb2) | av_hubert @cd1fd24 + `av_hubert_addons` | out of scope |
| 9 | AV-HuBERT (large) | `avhubert_large_lrs3_vc2` | linear + 24 | 1024 | LRS3 + VoxCeleb2 | av_hubert | out of scope |
| 10 | FaST-VGS | `fastvgs_coco` | 7 + 8 (from W2V2-small) | 768 | SpokenCOCO | FaST-VGS-Family @c10b928 | out of scope |
| 11 | FaST-VGS+ | `fastvgs_plus_coco` | 7 + 12 | 768 | SpokenCOCO | FaST-VGS-Family @c10b928 | out of scope |
| — | rand-init | `randominit` | 7 + 12/24 | 768/1024 | none | reference builds `Wav2Vec2Model(cfg)` from the W2V2 checkpoint config | **done** (W2V2 arch; we also add a HuBERT-arch rand-init) |

The scope (models 1–2 now, 3–4 next) was set by you. No other checkpoint or variant has been substituted.

## 2. Checkpoints in use (identity record)
| File | SHA-256 | Embedded provenance |
|---|---|---|
| `models/fairseq/wav2vec2_base.pt` (= reference `wav2vec_small.pt`) | `c66c39ea…4a26` | arch `wav2vec2`, 12 × 768, task `audio_pretraining`, data `/private/home/abaevski/data/librispeech/full`, 398,446 updates, `normalize=False`, 94.4M params |
| `models/fairseq/hubert_base_ls960.pt` (= reference `hubert_small.pt`) | `1703cf8d…8c8d` | arch `hubert`, 12 × 768, task `hubert_pretraining`, data `/checkpoint/wnhsu/.../250K_50hz_km100...`, 400,000 updates, `normalize=False`, 94.4M params |
| `downstream/ckpts/*.converted.pt` | see `environment/checkpoint_sha256.txt` | s3prl's fairseq-free conversion of the two files above; layer outputs verified identical to ours (corr 1.000000) |

The embedded training paths and update counts match the official fairseq releases: `wav2vec_small.pt` (LibriSpeech 960 h, 400k updates) and `hubert_base_ls960.pt`.

## 3. Loading checks (§3.4–3.6)
| Check | Result |
|---|---|
| Loads in fairseq (our env) and in the reference env (fairseq @0b54d9f + addons) | ✅ both |
| Finite hidden states for all 2,693 utterances × 13 layers | ✅ (asserted during extraction) |
| CNN blocks C1–C7, layer 0 (transformer input) and T1–T12 accessible | ✅ via hooks; T12 equals fairseq's output (diff 0.0) |
| s3prl `hidden_state_i` equals our `layer_i` | ✅ max \|diff\| ≤ 0.002 (float16 storage), corr 1.000000 |
| Package incompatibilities found and patched | fairseq Python-3.11 dataclass defaults; transformer pad frame (`required_seq_len_multiple=2`); `HubertModel` has no `.cfg`; librosa needs `setuptools<81`; torchaudio 2.11 removed `load` / `set_audio_backend` (s3prl shim). All diffs are in `environment/patches/`. |
