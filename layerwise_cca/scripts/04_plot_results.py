#!/usr/bin/env python3
"""Step 5: plot layer-wise PWCCA curves (paper Figs. 1-4) from results/<exp>/<variant>.csv.

  --group base   (default) results/plots/{intra,mel,phone,word}.png and all_base.png
  --group large  results/plots/{intra,mel,phone,word}_large.png and all_large.png
Pretrained = solid line, rand-init = dashed line in the same hue; shaded band = +/-1 std over 9 runs.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.paths import RESULTS_DIR  # noqa: E402

GROUPS = {'base': {'wav2vec2_base': ('W2V2-base', '#2a78d6', 'o'), 'hubert_base': ('HuBERT-base', '#eb6834', 's')},
          'large': {'wav2vec2_large': ('W2V2-large', '#2a78d6', 'o'), 'hubert_large': ('HuBERT-large', '#eb6834', 's')}}
MODELS = GROUPS['base']
TITLES = {'intra': 'CCA similarity with local features (Fig. 1)',
          'mel': 'CCA similarity with mel filterbank (Fig. 2)',
          'phone': 'CCA similarity with phone labels (Fig. 3)',
          'word': 'CCA similarity with word labels (Fig. 4)'}


def tick(stage: str) -> str:
    kind, i = stage.split('_')
    return f'C{i}' if kind == 'cnn' else (i if kind == 'layer' else stage)


def read(exp, variant):
    p = RESULTS_DIR / exp / f'{variant}.csv'
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p)))
    return ([r['stage'] for r in rows], [float(r['mean_pwcca']) for r in rows],
            [float(r['std_pwcca']) for r in rows])


def draw(ax, exp):
    stages_all = []
    for key, (name, color, marker) in MODELS.items():
        for suffix, style, label in (('', '-', name), ('_randinit', '--', f'{name} rand-init')):
            res = read(exp, key + suffix)
            if res is None:
                continue
            stages, mean, std = res
            stages_all = stages if len(stages) > len(stages_all) else stages_all
            x = range(len(stages))
            ax.plot(x, mean, style, color=color, marker=marker, markersize=5, linewidth=2,
                    markerfacecolor=color if suffix == '' else 'white', label=label)
            ax.fill_between(x, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                            color=color, alpha=0.12, linewidth=0)
    ax.set_xticks(range(len(stages_all)), [tick(s) for s in stages_all], fontsize=8 if len(stages_all) < 20 else 6)
    n_t = sum(1 for s in stages_all if s.startswith('layer_') and s != 'layer_0')
    ax.set_xlabel(f'Layer (C1-C7 = CNN blocks, C7 = CNN output; 1-{n_t} = transformer)' if exp == 'mel'
                  else 'Transformer layer number')
    ax.set_ylabel('CCA similarity (PWCCA)')
    ax.set_ylim(0, 1)
    ax.set_title(TITLES[exp], fontsize=10)
    ax.grid(True, color='#e4e3df', linewidth=0.6)
    ax.spines[['top', 'right']].set_visible(False)


def main() -> int:
    global MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', choices=list(GROUPS), default='base')
    args = ap.parse_args()
    MODELS = GROUPS[args.group]
    sfx = '' if args.group == 'base' else f'_{args.group}'
    out = RESULTS_DIR / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    exps = [e for e in TITLES if (RESULTS_DIR / e).exists()]
    for exp in exps:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        draw(ax, exp)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f'{exp}{sfx}.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, exp in zip(axes.flat, TITLES):
        if exp in exps:
            draw(ax, exp)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / f'all_{args.group}.png', dpi=160)
    print(f'Wrote plots for {exps} to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
