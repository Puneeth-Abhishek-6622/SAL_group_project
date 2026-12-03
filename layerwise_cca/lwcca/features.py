"""Model-independent feature helpers: audio loading, frame counts, and segment-to-frame mapping.

The prescribed log-mel features are computed separately with librosa 0.9.1
(scripts/02b_reference_mel.py, run in the `layerwise-ref` env)."""
from __future__ import annotations

import numpy as np
import soundfile as sf

from .paths import audio_path

SR = 16000
FRAME_WINDOW = 400  # samples (25 ms), receptive field of the CNN encoder
FRAME_STRIDE = 320  # samples (20 ms)
FRAME_SEC = FRAME_STRIDE / SR

# Box-filter (kernel, stride) that maps CNN block i onto the 10 ms mel grid; block 7 is compared
# with every other mel frame. Values from the reference code (codes/prepare/prepare_utils.py).
CNN_TO_MEL10 = {1: (79, 32), 2: (39, 16), 3: (19, 8), 4: (9, 4), 5: (4, 2), 6: (2, 1)}


def load_audio(utt_id: str) -> np.ndarray:
    wav, sr = sf.read(str(audio_path(utt_id)), dtype='float32')
    assert sr == SR and wav.ndim == 1
    return wav


def num_frames(num_samples: int) -> int:
    return (num_samples - FRAME_WINDOW) // FRAME_STRIDE + 1


def segment_frames(start: float, end: float, n_frames: int, middle_third: bool) -> np.ndarray:
    """Reference rule (model_utils.get_segment_idx): frames floor(start/20ms) .. ceil(end/20ms)-1;
    for phones, drop floor((n+1)/3) frames at each end so only the middle third is pooled."""
    s = int(np.floor(start / FRAME_SEC))
    e = int(np.ceil(end / FRAME_SEC))
    if middle_third:
        off = (e - s + 1) // 3
        s, e = s + off, e - off
    if e == s:
        e += 1
    e = min(e, n_frames)
    assert 0 <= s < e, (start, end, n_frames, s, e)
    return np.arange(s, e)


def box_pool(feat: np.ndarray, kernel: int, stride: int) -> np.ndarray:
    """Mean over windows of `kernel` frames every `stride` frames (conv1d with a 1/k box filter)."""
    n = (feat.shape[0] - kernel) // stride + 1
    cs = np.vstack([np.zeros((1, feat.shape[1])), np.cumsum(feat, axis=0, dtype=np.float64)])
    starts = np.arange(n) * stride
    return ((cs[starts + kernel] - cs[starts]) / kernel).astype(np.float32)
