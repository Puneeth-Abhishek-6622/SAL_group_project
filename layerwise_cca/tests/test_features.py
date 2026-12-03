"""Checks for the prescribed segment pooling and the CNN-to-mel box pooling. Run: python tests/test_features.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.features import box_pool, segment_frames  # noqa: E402


def reference_get_segment_idx(start, end, len_utt, offset):
    """Line-for-line transcription of the reference model_utils.FeatExtractor.get_segment_idx."""
    start_id = int(np.floor(float(start) / 0.02))
    end_id = int(np.ceil(float(end) / 0.02))
    off = int(np.floor((end_id - start_id + 1) / 3)) if offset else 0
    start_id += off
    end_id -= off
    if end_id == start_id:
        end_id += 1
    if end_id == len_utt + 1:
        end_id = len_utt
    return np.arange(start_id, end_id)


def test_segment_frames_match_reference():
    rng = np.random.default_rng(0)
    for _ in range(5000):
        T = int(rng.integers(50, 800))
        s = round(float(rng.uniform(0, T * 0.02 - 0.05)), 2)
        e = round(min(s + float(rng.uniform(0.01, 1.2)), T * 0.02 + 0.015), 2)
        for phone in (True, False):
            ref = reference_get_segment_idx(s, e, T, phone)
            if ref[-1] >= T:  # the reference would raise IndexError here; ours clips to the last frame
                assert segment_frames(s, e, T, phone)[-1] == T - 1
                continue
            assert np.array_equal(segment_frames(s, e, T, phone), ref)


def test_middle_third_example():
    # 0.54-0.64 s -> frames 27..31 (5 frames); offset 2 -> only frame 29 is pooled
    assert segment_frames(0.54, 0.64, 100, middle_third=True).tolist() == [29]
    assert segment_frames(0.54, 0.64, 100, middle_third=False).tolist() == [27, 28, 29, 30, 31]


def test_box_pool_matches_conv1d_definition():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1000, 7)).astype(np.float32)
    for k, st in [(79, 32), (39, 16), (2, 1), (4, 2)]:
        out = box_pool(x, k, st)
        ref = np.stack([x[i * st:i * st + k].mean(0) for i in range((len(x) - k) // st + 1)])
        assert out.shape == ref.shape and np.allclose(out, ref, atol=1e-5)


if __name__ == '__main__':
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print(f'PASS  {name}')
            except AssertionError as e:
                failed += 1
                print(f'FAIL  {name}  {e!r}')
    raise SystemExit(failed)
