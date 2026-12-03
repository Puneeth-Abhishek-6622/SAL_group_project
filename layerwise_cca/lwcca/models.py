"""Load fairseq wav2vec2 / HuBERT (pretrained or randomly initialised) and capture every layer.

Captured representations for one utterance (batch size 1, no masking):
  cnn[i]   i = 1..7  output of CNN block i, [T_i, 512]; cnn[7] is the CNN feature-encoder output
  layer[0]           transformer input: proj(CNN) + pos_conv, followed by LayerNorm in post-LN models
                     (base); pre-LN models (large, layer_norm_first=True) have no LayerNorm here.
                     This follows the authors' reference code (layer_results[0]); the paper text calls
                     it "local features".
  layer[l] l = 1..L  output of transformer block l, [T, D] (raw residual stream, as layer_results[l];
                     pre-LN models apply the encoder's final LayerNorm only after block L)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .paths import WORKSPACE


@dataclass
class LayerOutputs:
    cnn: dict[int, np.ndarray] = field(default_factory=dict)
    layer: dict[int, np.ndarray] = field(default_factory=dict)


class LayerwiseModel:
    def __init__(self, checkpoint: str, rand_init: bool = False, seed: int = 0, device: str = 'cuda'):
        from fairseq import checkpoint_utils
        # True fp32 on Ampere+/Blackwell (cuDNN uses TF32 for fp32 convolutions by default), so the
        # features match the reference extraction, which runs with NVIDIA_TF32_OVERRIDE=0.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([str(WORKSPACE / checkpoint)])
        if rand_init:
            # Same architecture, weights left at fairseq's initialisation.
            torch.manual_seed(seed)
            model = task.build_model(cfg.model)
        else:
            model = models[0]
        self.model = model.eval().to(device)
        self.device = device
        self.normalize = bool(getattr(task.cfg, 'normalize', False))
        self.num_layers = len(self.model.encoder.layers)
        self.conv_spec = [(l[0].kernel_size[0], l[0].stride[0]) for l in self.model.feature_extractor.conv_layers]
        self._cap: dict[str, dict[int, torch.Tensor]] = {'cnn': {}, 'layer': {}}
        for i, block in enumerate(self.model.feature_extractor.conv_layers, start=1):
            block.register_forward_hook(self._hook('cnn', i))
        self.model.encoder.layers[0].register_forward_pre_hook(self._pre_hook('layer', 0))
        for l, block in enumerate(self.model.encoder.layers, start=1):
            block.register_forward_hook(self._hook('layer', l))

    def _hook(self, kind: str, idx: int):
        def fn(_module, _inp, out):
            self._cap[kind][idx] = out[0] if isinstance(out, tuple) else out
        return fn

    def _pre_hook(self, kind: str, idx: int):
        def fn(_module, inp):
            self._cap[kind][idx] = inp[0]
        return fn

    @torch.inference_mode()
    def __call__(self, wav: np.ndarray, with_cnn: bool = False) -> LayerOutputs:
        x = torch.from_numpy(wav).float().to(self.device).unsqueeze(0)
        if self.normalize:
            x = torch.nn.functional.layer_norm(x, x.shape[1:])
        self._cap = {'cnn': {}, 'layer': {}}
        self.model.extract_features(x, padding_mask=None, mask=False)
        out = LayerOutputs()
        # CNN tensors are [B, C, T]; transformer tensors are [T, B, C].
        if with_cnn:
            out.cnn = {i: t[0].T.float().cpu().numpy() for i, t in self._cap['cnn'].items()}
        # The encoder pads odd-length inputs by one masked frame (required_seq_len_multiple=2)
        # and strips it only after the last block, so trim every layer to the CNN frame count T.
        T = self._cap['cnn'][len(self.conv_spec)].shape[-1]
        for l in range(0, self.num_layers + 1):
            out.layer[l] = self._cap['layer'][l][:T, 0].float().cpu().numpy()
        return out

    @torch.inference_mode()
    def post_encoder(self, last_layer: np.ndarray) -> np.ndarray:
        """What fairseq applies after block L: the final LayerNorm in pre-LN models, nothing otherwise."""
        if not self.model.encoder.layer_norm_first:
            return last_layer
        x = torch.from_numpy(last_layer).to(self.device)
        return self.model.encoder.layer_norm(x).float().cpu().numpy()

    @torch.inference_mode()
    def final_output(self, wav: np.ndarray) -> np.ndarray:
        """fairseq's own final-layer output, used to validate the hooks."""
        x = torch.from_numpy(wav).float().to(self.device).unsqueeze(0)
        if self.normalize:
            x = torch.nn.functional.layer_norm(x, x.shape[1:])
        res = self.model.extract_features(x, padding_mask=None, mask=False)
        y = res['x'] if isinstance(res, dict) else res[0]
        return y[0].float().cpu().numpy()


def receptive_fields(conv_spec: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(receptive field, cumulative stride) in samples after each CNN block."""
    rf, stride, out = 1, 1, []
    for k, s in conv_spec:
        rf += (k - 1) * stride
        stride *= s
        out.append((rf, stride))
    return out
