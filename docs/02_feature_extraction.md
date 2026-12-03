# Step 2 — Representation Extraction

**Status:** DONE for all 4 variants, 2026-10-28
**Code:**
- `layerwise_cca/scripts/02_extract_representations.py`
- `layerwise_cca/lwcca/{models,features}.py`

**Outputs:** `layerwise_cca/features/`

**Commands:**
```bash
cd /mnt/storage/puneeth/sal_project_experiments/layerwise_cca
python scripts/02_extract_representations.py --mel                      # shared log-mel, once
python -u scripts/02_extract_representations.py --variant wav2vec2_base
python -u scripts/02_extract_representations.py --variant hubert_base
python -u scripts/02_extract_representations.py --variant wav2vec2_base_randinit
python -u scripts/02_extract_representations.py --variant hubert_base_randinit
```

## 1. Models
| Variant | Checkpoint | Notes |
|---|---|---|
| `wav2vec2_base` | `models/fairseq/wav2vec2_base.pt` | fairseq `Wav2Vec2Model`, 12 layers, 768-d, `normalize=False` |
| `hubert_base` | `models/fairseq/hubert_base_ls960.pt` | fairseq `HubertModel`, 12 layers, 768-d, `normalize=False` |
| `*_randinit` | same config | built with `task.build_model(cfg.model)` after `torch.manual_seed(2026)`, so weights are fairseq's initialisation |

- Inference: `model.extract_features(wav, padding_mask=None, mask=False)` in eval mode, so there is no masking, dropout, or layerdrop.
- One utterance per forward pass, so there is no padding.

## 2. What is captured (forward hooks)
| Name | Hook point | Shape |
|---|---|---|
| `cnn_1..cnn_7` | output of each `feature_extractor.conv_layers[i]` (conv → norm → GELU); `cnn_7` = CNN feature-encoder output | [T_i, 512] |
| `layer_0` | **input to transformer block 1** = LayerNorm(proj(LayerNorm(CNN)) + pos_conv), captured with a forward *pre*-hook on `encoder.layers[0]` | [T, 768] |
| `layer_1..layer_12` | output of each `encoder.layers[l]` | [T, 768] |

- **Revision 2: definition of layer 0.** The paper's text says layer 0 is "the output of the CNN feature encoder". The authors' reference code (`modellib_addons/.../wav2vec2.py`, `layer_results = [(x, x, x)]` before the first block) instead uses the **transformer input**: the projected CNN features plus the convolutional positional embedding, after LayerNorm.
  - The first run used the raw 512-d CNN output.
  - With that definition, rand-init CCA-intra came out flat at about 0.48. The paper's Fig. 1 shows about 0.95 → 0.8.
  - The reason: a random transformer with residual connections stays close to *its own input*, but that input already contains the random positional-convolution mixing.
  - **We now follow the reference code.** The raw CNN output is still stored as `cnn_7` and used as C7 in CCA-mel.
- **Bug found and fixed during development:** fairseq pads odd-length inputs to an even number of frames (`required_seq_len_multiple=2`). It strips the pad frame only after the last transformer block, so the hooked block outputs had T+1 frames. They are now trimmed to T.
- **Check:** for the first 5 utterances, the hooked `layer_12` output is compared with fairseq's own `extract_features` output. The **max abs diff is 0.0** for every variant.
- **Check:** T = ⌊(N − 400)/320⌋ + 1 for every utterance, and every output is finite. Both are asserted.

## 3. Frame grid and alignment
- CNN receptive field and cumulative stride after each block (computed from the checkpoint):
  `(10,5) (20,10) (40,20) (80,40) (160,80) (240,160) (400,320)` samples.
- So model frame t covers samples [320t, 320t+400), a 25 ms window with a 20 ms hop.
- **CNN blocks C1–C6** run at higher frame rates. For each final frame t, the script averages the block-i frames whose receptive field lies completely inside [320t, 320t+400) (`pool_cnn_to_final_grid`). C7 maps one-to-one.
- **Log-mel:** `torchaudio` MelSpectrogram with 80 mels, `n_fft=win=400`, `hop=320`, `center=False`, power 2, then log(·+1e-6). This yields **exactly T frames over the same windows**, and the frame counts are asserted equal. librosa could not be used because it is broken in this env (missing `pkg_resources`).

## 4. Segment pooling (phone and word spans)
- Frame t belongs to segment [start, end) if its window centre (320t+200)/16000 s lies in the segment.
  - If no centre falls inside, the frame nearest the segment midpoint is used.
  - In practice this almost never happens: the MFA minimum phone duration is 30 ms.
- **Representation = mean over those frames**, for `layer_0..layer_12`. This matches the reference repo's README ("mean-pooled phone-level / word-level representations").

## 5. Storage layout
| File | Contents | Size per variant |
|---|---|---|
| `features/<variant>/frames.h5` | layer-major `layer_0..12` [455,013 × 768] and `cnn_1..7` [455,013 × 512], float16, for the **1,244 utterances in the union of the 3 frame sets**; `utt_ids`, `offsets`, `lengths` index | ≈12.5 GB |
| `features/<variant>/segments.h5` | `{phone,word}_set{k}/layer_l` [items × 768] float32 | ≈1.7 GB |
| `features/mel/frames.h5` | `mel` [455,013 × 80] with the same index | 0.15 GB |
| `features/<variant>/summary.json` | counts, hook check, runtime | — |

- Each variant does one pass over the **2,693 utterances** needed by any sample set, which takes about 4 min on the RTX PRO 4000.
- **Performance fix:** the first version wrote ~540k single rows into HDF5 and used chunks larger than the chunk cache, and it stalled. Segments are now pooled in memory and written once, and a 256 MB chunk cache is set.
- A second fix: `HubertModel` has no `.cfg` attribute, so the hidden size is read from `encoder.embedding_dim`.

## 6. Run results (revision 2, final)
Total disk use: 53 GB (4 × ~14 GB, plus 139 MB for mel).

| Variant | Utterances | Frames stored | Hook vs fairseq diff | Time |
|---|---|---|---|---|
| wav2vec2_base | 2,693 | 455,013 | 0.0 | 228 s |
| hubert_base | 2,693 | 455,013 | 0.0 | 226 s |
| wav2vec2_base_randinit | 2,693 | 455,013 | 0.0 | 221 s |
| hubert_base_randinit | 2,693 | 455,013 | 0.0 | 222 s |

Note: both rand-init models use the same seed and an identical CNN architecture, so their **CNN blocks C1–C7 are identical**, and the C1–C7 rand-init curves coincide exactly. Their transformers differ only in minor configuration, so their curves almost coincide too.
