"""Local patch (sal_project_experiments): torchaudio >= 2.9 removed set_audio_backend and moved
load/info to torchcodec. Restore the three APIs s3prl uses on top of soundfile, keeping
torchaudio's return conventions: load -> (float32 tensor [channels, frames], sample_rate)."""
from types import SimpleNamespace

import soundfile as sf
import torch
import torchaudio


def _load(path, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **_):
    stop = None if num_frames is None or num_frames < 0 else frame_offset + num_frames
    wav, sr = sf.read(str(path), start=frame_offset, stop=stop, dtype='float32', always_2d=True)
    wav = torch.from_numpy(wav)
    return (wav.T.contiguous() if channels_first else wav), sr


def _info(path, **_):
    i = sf.info(str(path))
    return SimpleNamespace(sample_rate=i.samplerate, num_frames=i.frames, num_channels=i.channels,
                           bits_per_sample=0, encoding=i.subtype)


torchaudio.load = _load
torchaudio.info = _info
torchaudio.set_audio_backend = lambda *_args, **_kwargs: None

# Removed submodules imported (but never called) by upstreams/downstreams we do not use.
# Stubs keep `from s3prl import hub` importable; any actual call raises.
import sys as _sys
import types as _types


def _unavailable(*_args, **_kwargs):
    raise NotImplementedError('removed in torchaudio >= 2.9; not used by this project')


def _stub_getattr(attr):
    if attr.startswith('__'):
        raise AttributeError(attr)
    return _unavailable


for _name in ('sox_effects', 'backend'):
    if not hasattr(torchaudio, _name):
        _mod = _types.ModuleType(f'torchaudio.{_name}')
        _mod.__getattr__ = _stub_getattr
        _sys.modules[f'torchaudio.{_name}'] = _mod
        setattr(torchaudio, _name, _mod)
