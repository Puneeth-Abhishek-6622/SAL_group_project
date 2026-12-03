#!/usr/bin/env python3
"""Step 4: layer-wise PWCCA experiments (paper Figs. 1-4).

  --exp intra   X = transformer layer l (1..L), Y = layer 0 (transformer input)  frame span
  --exp mel     X = CNN block C1..C7 and transformer T1..TL, Y = log-mel         frame span
                (reference timing: C1..C6 box-pooled onto the 10 ms mel grid; C7 and T1..TL
                 at 20 ms against every other 10 ms mel frame)
  --exp phone   X = layer 0..L (mean-pooled), Y = one-hot phone (39)         phone span
  --exp word    X = layer 0..L (mean-pooled), Y = one-hot word (500)         word span

For every layer: 3 sample sets x 3 splits; learn on train (8 folds), pick eps on dev, score test.
Writes results/<exp>/<variant>_runs.csv (one row per run) and <variant>.csv (mean/std per layer).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.paths import FEATURES_DIR, RESULTS_DIR, SAMPLES_DIR, load_config  # noqa: E402
from lwcca.pwcca import pwcca_train_dev_test as pwcca_cpu  # noqa: E402
from lwcca.sampling import DEV_FOLD, TEST_FOLD  # noqa: E402

SPAN = {'intra': 'frame', 'mel': 'frame', 'phone': 'phone', 'word': 'word'}


def frame_rows(h5, utts):
    """Row indices (into the layer-major frame arrays) and per-row utterance position for `utts`."""
    ids = [u.decode() for u in h5['utt_ids'][:]]
    pos = {u: i for i, u in enumerate(ids)}
    off, ln = h5['offsets'][:], h5['lengths'][:]
    rows = [np.arange(off[pos[u]], off[pos[u]] + ln[pos[u]]) for u in utts]
    owner = np.concatenate([np.full(len(r), i) for i, r in enumerate(rows)])
    return np.concatenate(rows), owner


def stages(exp, num_layers):
    if exp == 'intra':
        return [f'layer_{l}' for l in range(1, num_layers + 1)]
    if exp == 'mel':
        return [f'cnn_{i}' for i in range(1, 8)] + [f'layer_{l}' for l in range(1, num_layers + 1)]
    return [f'layer_{l}' for l in range(0, num_layers + 1)]


def mel10_views(feat_dir, utts, stage, sample_folds):
    """C1..C6 vs the 10 ms mel; both truncated to the shorter length per utterance."""
    xs, ys, owner = [], [], []
    with h5py.File(feat_dir / 'frames10.h5', 'r') as f10, \
            h5py.File(FEATURES_DIR / 'mel_ref' / 'mel10.h5', 'r') as mh:
        for i, u in enumerate(utts):
            x, m = f10[u][stage][:], mh[u][:]
            assert len(x) <= len(m) + 1, (u, stage, len(x), len(m))
            n = min(len(x), len(m))
            xs.append(x[:n]), ys.append(m[:n]), owner.append(np.full(n, i))
    owner = np.concatenate(owner)
    return (np.concatenate(xs).astype(np.float64), np.concatenate(ys).astype(np.float64),
            [np.asarray(f)[owner] for f in sample_folds])


def mel20(utts, lengths):
    """Every other 10 ms mel frame, truncated to the model's 20 ms frame count."""
    with h5py.File(FEATURES_DIR / 'mel_ref' / 'mel10.h5', 'r') as mh:
        out = []
        for u, T in zip(utts, lengths):
            m = mh[u][::2]
            assert len(m) >= T, (u, len(m), T)
            out.append(m[:T])
    return np.concatenate(out).astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True, choices=list(SPAN))
    ap.add_argument('--variant', required=True)
    ap.add_argument('--device', default='cpu', help='cpu (NumPy) or cuda (lwcca.pwcca_torch, same float64 maths)')
    ap.add_argument('--out-suffix', default='', help='appended to the output file names, e.g. _gpu')
    args = ap.parse_args()
    cfg = load_config()
    span, grid = SPAN[args.exp], cfg['epsilon_grid']
    if args.device == 'cpu':
        pwcca_train_dev_test = pwcca_cpu
    else:
        from functools import partial
        from lwcca.pwcca_torch import pwcca_train_dev_test as pwcca_gpu
        pwcca_train_dev_test = partial(pwcca_gpu, device=args.device)
    out_dir = RESULTS_DIR / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_dir = FEATURES_DIR / args.variant
    with h5py.File(feat_dir / 'frames.h5', 'r') as h5:
        num_layers = sum(1 for name in h5 if name.startswith('layer_')) - 1  # layer_0..layer_L

    runs, t0 = [], time.time()
    for k in range(cfg['num_sample_sets']):
        sample = json.load(open(SAMPLES_DIR / f'{span}_set{k}.json'))
        if span == 'frame':
            fh = h5py.File(feat_dir / 'frames.h5', 'r')
            utts = [it['utt_id'] for it in sample['items']]
            rows, owner = frame_rows(fh, utts)
            folds20 = [np.asarray(f)[owner] for f in sample['folds']]  # utterance folds -> frame folds
            if args.exp == 'intra':
                y20 = fh['layer_0'][:][rows].astype(np.float64)
            else:
                y20 = mel20(utts, np.bincount(owner, minlength=len(utts)))

            def views(st, fh=fh, rows=rows, y20=y20, folds20=folds20, utts=utts, sample=sample):
                if st in {f'cnn_{i}' for i in range(1, 7)}:
                    return mel10_views(feat_dir, utts, st, sample['folds'])
                return fh[st][:][rows].astype(np.float64), y20, folds20
        else:
            sh = h5py.File(feat_dir / 'segments.h5', 'r')
            labels = [it['label'] for it in sample['items']]
            classes = sorted(set(labels))
            y = np.eye(len(classes))[[classes.index(l) for l in labels]]
            seg_folds = [np.asarray(f) for f in sample['folds']]

            def views(st, sh=sh, y=y, seg_folds=seg_folds, k=k):
                return sh[f'{span}_set{k}/{st}'][:].astype(np.float64), y, seg_folds

        for st in stages(args.exp, num_layers):
            x, y, folds = views(st)
            for s, f in enumerate(folds):
                r = pwcca_train_dev_test(x, y, np.where(f < DEV_FOLD)[0], np.where(f == DEV_FOLD)[0],
                                         np.where(f == TEST_FOLD)[0], grid)
                runs.append({'stage': st, 'set': k, 'split': s, 'n_train': int((f < DEV_FOLD).sum()),
                             'n_test': int((f == TEST_FOLD).sum()), 'test_pwcca': r.test_score,
                             'dev_pwcca': r.dev_score, 'eps_x': r.eps_x, 'eps_y': r.eps_y,
                             'top_train_corr': float(r.train_corrs[0])})
            last = [rr['test_pwcca'] for rr in runs[-len(folds):]]
            print(f'{args.exp} {args.variant} set{k} {st:9s} test={np.mean(last):.3f} '
                  f'(eps {r.eps_x:g},{r.eps_y:g})  {time.time() - t0:.0f}s', flush=True)

    with open(out_dir / f'{args.variant}{args.out_suffix}_runs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    with open(out_dir / f'{args.variant}{args.out_suffix}.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stage', 'mean_pwcca', 'std_pwcca', 'n_runs'])
        for st in stages(args.exp, num_layers):
            v = [r['test_pwcca'] for r in runs if r['stage'] == st]
            w.writerow([st, f'{np.mean(v):.4f}', f'{np.std(v):.4f}', len(v)])
    print(f'Wrote {out_dir}/{args.variant}{args.out_suffix}.csv  ({time.time() - t0:.0f}s)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
