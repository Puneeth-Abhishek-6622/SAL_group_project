#!/usr/bin/env python3
"""Step 2b: prescribed 80-dim log-mel features (reference codes/prepare/extract_fbank.py settings).

Run with the `layerwise-ref` env, which has the pinned librosa 0.9.1:
  /home/spl-domain/anaconda3/envs/layerwise-ref/bin/python scripts/02b_reference_mel.py

Writes features/mel_ref/mel10.h5: one dataset per frame-set utterance, [frames_10ms, 80] float32.
Settings: peak-normalise to 0.999, pre-emphasis 0.97, n_fft 2048, win 400, hop 160 (10 ms),
fmin 50, magnitude (power=1), amplitude_to_db(top_db=80), then /80 + 1.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import librosa
import numpy as np
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.paths import FEATURES_DIR, SAMPLES_DIR, audio_path, load_config  # noqa: E402


def reference_log_mel(path: str) -> np.ndarray:
    wav, _ = librosa.load(path, sr=16000)
    wav = wav / np.abs(wav).max() * 0.999
    mel = librosa.feature.melspectrogram(y=scipy.signal.lfilter([1, -0.97], [1], wav), sr=16000,
                                         n_fft=2048, n_mels=80, hop_length=160, win_length=400,
                                         fmin=50, power=1)
    logmel = librosa.amplitude_to_db(mel, top_db=80) / 80 + 1
    return logmel.T.astype(np.float32)


def main() -> int:
    cfg = load_config()
    utts = sorted({it['utt_id'] for k in range(cfg['num_sample_sets'])
                   for it in json.load(open(SAMPLES_DIR / f'frame_set{k}.json'))['items']})
    out = FEATURES_DIR / 'mel_ref' / 'mel10.h5'
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        mels = list(ex.map(reference_log_mel, [str(audio_path(u)) for u in utts], chunksize=16))
    with h5py.File(out, 'w') as h5:
        h5.attrs['settings'] = __doc__.split('Settings: ')[1].strip()
        h5.attrs['librosa_version'] = librosa.__version__
        for u, m in zip(utts, mels):
            assert np.isfinite(m).all() and m.shape[1] == 80
            h5.create_dataset(u, data=m)
    print(f'Wrote {out}: {len(utts)} utterances, {sum(len(m) for m in mels)} frames at 10 ms')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
