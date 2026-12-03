#!/usr/bin/env python3
"""Step 1: build the frame/phone/word sample sets and their train/dev/test folds.

Outputs, under layerwise_cca/data/samples/:
  {span}_set{k}.json          items + fold assignments for each split
  utterance_durations.csv     duration of every dev-clean utterance (used for checks)
  summary.json                counts and checks for docs/01_data_preparation.md
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.alignments import PHONES_39, load_phone_segments, load_word_segments, top_words  # noqa: E402
from lwcca.paths import SAMPLES_DIR, audio_path, load_config  # noqa: E402
from lwcca.sampling import DEV_FOLD, TEST_FOLD, assign_folds, sample_per_class, sample_utterances  # noqa: E402

FRAME_STRIDE, FRAME_WINDOW, SR = 320, 400, 16000


def num_frames(num_samples: int) -> int:
    return (num_samples - FRAME_WINDOW) // FRAME_STRIDE + 1


def main() -> int:
    cfg = load_config()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    phones = load_phone_segments()
    words = load_word_segments()
    utt_ids = sorted({s.utt_id for s in phones})
    print(f'MFA: {len(phones)} speech phone segments, {len(words)} word segments, {len(utt_ids)} utterances')

    # Utterance durations, used to verify that every segment lies inside its audio.
    durations = {}
    for u in utt_ids:
        info = sf.info(str(audio_path(u)))
        assert info.samplerate == SR, (u, info.samplerate)
        durations[u] = info.frames
    with open(SAMPLES_DIR / 'utterance_durations.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['utt_id', 'num_samples', 'duration_s', 'num_frames'])
        for u in utt_ids:
            w.writerow([u, durations[u], durations[u] / SR, num_frames(durations[u])])

    tol = 0.011  # MFA boundaries are rounded to 10 ms
    bad = [s for s in phones + words if not (0 <= s.start < s.end <= durations[s.utt_id] / SR + tol)]
    print(f'Segments outside audio bounds: {len(bad)}')
    assert not bad, bad[:5]

    vocab = top_words(words, cfg['sampling']['word']['vocab_size'], cfg['sampling']['word'].get('vocab_file'))
    available = {s.label for s in words}
    missing = [w for w in vocab if w not in available]
    print(f'Vocabulary: {len(vocab)} words ({"reference train-frequency list" if cfg["sampling"]["word"].get("vocab_file") else "dev-clean frequency"}); absent from dev-clean alignments: {missing}')
    vocab = [w for w in vocab if w in available]
    summary = {'utterances': len(utt_ids), 'phone_segments_total': len(phones),
               'word_segments_total': len(words), 'word_types_total': len(set(s.label for s in words)),
               'phone_classes_found': sorted(set(s.label for s in phones)),
               'vocab_min_count': min(Counter(s.label for s in words)[v] for v in vocab),
               'vocab_source': cfg['sampling']['word'].get('vocab_file', 'dev-clean frequency'),
               'sets': {}}
    assert summary['phone_classes_found'] == sorted(PHONES_39)

    for k in range(cfg['num_sample_sets']):
        # One independent stream per (set, span): changing one span's settings never alters another's samples.
        rngs = {span: np.random.default_rng([cfg['seed'], k, j]) for j, span in enumerate(('frame', 'phone', 'word'))}
        sets = {
            'frame': sample_utterances(utt_ids, cfg['sampling']['frame']['utterances_per_set'], rngs['frame']),
            'phone': sample_per_class(phones, PHONES_39, cfg['sampling']['phone']['max_per_class'], rngs['phone']),
            'word': sample_per_class(words, vocab, cfg['sampling']['word']['max_per_word'], rngs['word']),
        }
        for span, items in sets.items():
            rng = rngs[span]
            labels = None if span == 'frame' else [s.label for s in items]
            folds = [assign_folds(len(items), cfg['num_folds'], rng, labels) for _ in range(cfg['num_splits'])]
            if span == 'frame':
                records = [{'utt_id': u} for u in items]
                n_frames = sum(num_frames(durations[u]) for u in items)
            else:
                records = [{'utt_id': s.utt_id, 'label': s.label, 'start': s.start, 'end': s.end} for s in items]
                n_frames = None
            # Leakage check: no item is both in train and test of one split (holds by construction).
            for f in folds:
                assert not (set(np.where(f < DEV_FOLD)[0]) & set(np.where(f == TEST_FOLD)[0]))
            with open(SAMPLES_DIR / f'{span}_set{k}.json', 'w') as fh:
                json.dump({'span': span, 'set': k, 'seed': [cfg['seed'], k, ('frame', 'phone', 'word').index(span)], 'items': records,
                           'folds': [f.tolist() for f in folds]}, fh)
            labels = None if span == 'frame' else Counter(labels)
            info = {'items': len(items), 'utterances': len({r['utt_id'] for r in records}),
                    'test_items_per_split': [int((f == TEST_FOLD).sum()) for f in folds]}
            if n_frames is not None:
                info['frames'] = n_frames
            if labels is not None:
                info['classes'] = len(labels)
                info['min_per_class'] = min(labels.values())
                info['max_per_class'] = max(labels.values())
            summary['sets'][f'{span}_set{k}'] = info
            print(f'{span}_set{k}: {info}')

    with open(SAMPLES_DIR / 'summary.json', 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'Wrote samples to {SAMPLES_DIR}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
