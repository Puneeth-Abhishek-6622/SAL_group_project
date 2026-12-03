"""Analysis of the base-model noise experiment (docs/13_noise_finetuning.md): PR, wav2vec2-base / HuBERT-base,
layers 4 6 8 10 12, conditions _rep (frozen, clean-trained probe), _mc (frozen, noise-trained probe), _ftmc (layers
below the probe fine-tuned + noise-trained probe); tested clean and at 20/10/5/0 dB. Partial results are fine.
Writes downstream/summary/noise_ft/: per_layer.csv, best_layer.csv, gains.csv, cca_link.csv, per_layer.png, best_layer.png
Usage: python downstream/noise_ft_analysis.py   (env puneeth-experiments; through on_cair.sh)"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

W = Path('/mnt/storage/puneeth/sal_project_experiments')
RES, NOISE, CCA = W / 'downstream' / 'results' / 'pr', W / 'downstream' / 'results_noise' / 'pr', W / 'layerwise_cca' / 'results'
OUT = W / 'downstream' / 'summary' / 'noise_ft'; OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['wav2vec2_base', 'hubert_base']; MNAME = {'wav2vec2_base': 'wav2vec2-base', 'hubert_base': 'HuBERT-base'}
LAYERS = [4, 6, 8, 10, 12]; CONDS = ['_rep', '_mc', '_ftmc']
CNAME = {'_rep': 'frozen, clean probe', '_mc': 'frozen, noise-trained probe', '_ftmc': 'fine-tuned below L, noise-trained'}
SNRS = ['clean', 20, 10, 5, 0]


def per(f):
    if not f.exists():
        return None
    m = re.search(r'^test per: ([0-9.eE+-]+)', f.read_text(), re.M)
    return 100 * float(m.group(1)) if m else None


def get(model, layer, cond, snr):
    d = f'layer_{layer}{cond}'
    return per(RES / model / d / 'test_result.txt') if snr == 'clean' else per(NOISE / model / d / f'awgn{snr}.txt')


def cca(exp, model, snr):
    f = CCA / exp / (f'{model}.csv' if snr == 'clean' else f'{model}__awgn{snr}.csv')
    return {int(r['stage'][6:]): float(r['mean_pwcca']) for r in csv.DictReader(open(f)) if r['stage'].startswith('layer_')} if f.exists() else {}


f2 = lambda x: '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.2f}'
V = {(m, l, c, s): get(m, l, c, s) for m in MODELS for l in LAYERS for c in CONDS for s in SNRS}
# protocol PER (batch 16, old server) for reference
proto = {(m, l): per(RES / m / f'layer_{l}' / 'test_result.txt') for m in MODELS for l in LAYERS}

rows = [(m, l, c, s, f2(V[(m, l, c, s)])) for m in MODELS for l in LAYERS for c in CONDS for s in SNRS]
csv.writer(open(OUT / 'per_layer.csv', 'w', newline='')).writerows([('model', 'layer', 'condition', 'snr', 'PER_percent')] + rows)

best, gains, link = [], [], []
for m in MODELS:
    for c in CONDS:
        for s in SNRS:
            v = {l: V[(m, l, c, s)] for l in LAYERS if V[(m, l, c, s)] is not None}
            if v:
                b = min(v, key=v.get)
                best.append((m, c, s, b, f2(v[b]), len(v)))
            for e in ('phone', 'word'):   # does (noisy) CCA still rank the layers under this condition?
                cc = cca(e, m, s); ls = [l for l in v if l in cc]
                r = spearmanr([cc[l] for l in ls], [-v[l] for l in ls]).statistic if len(ls) >= 4 else float('nan')
                link.append((m, c, s, e, len(ls), f'{r:.3f}' if not np.isnan(r) else ''))
    for l in LAYERS:
        for s in SNRS:
            r, mc, ft = (V[(m, l, c, s)] for c in CONDS)
            gains.append((m, l, s, f2(r), f2(mc), f2(ft), f2(r - mc if r is not None and mc is not None else None),
                          f2(mc - ft if mc is not None and ft is not None else None)))
w = lambda n, h, d: csv.writer(open(OUT / n, 'w', newline='')).writerows([h] + d)
w('best_layer.csv', ('model', 'condition', 'snr', 'best_layer', 'PER_percent', 'layers_available'), best)
w('gains.csv', ('model', 'layer', 'snr', 'PER_rep', 'PER_mc', 'PER_ftmc', 'gain_noise_probe', 'gain_finetune'), gains)
w('cca_link.csv', ('model', 'condition', 'snr', 'cca', 'n_layers', 'rho_cca_vs_100minusPER'), link)

# figures
SC = {'clean': 'black', 20: '#2c7bb6', 10: '#abd9e9', 5: '#fdae61', 0: '#d7191c'}
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for i, m in enumerate(MODELS):
    for j, c in enumerate(CONDS):
        for s in SNRS:
            pts = [(l, V[(m, l, c, s)]) for l in LAYERS if V[(m, l, c, s)] is not None]
            if pts:
                ax[i, j].plot(*zip(*pts), 'o-', color=SC[s], label=str(s) + ('' if s == 'clean' else ' dB'))
        ax[i, j].set_title(f'{MNAME[m]}: {CNAME[c]}', fontsize=9); ax[i, j].grid(alpha=.3); ax[i, j].set_xticks(LAYERS)
    ax[i, 0].set_ylabel('PER (%)')
ax[0, 0].legend(fontsize=8); [a.set_xlabel('layer') for a in ax[1]]
fig.tight_layout(); fig.savefig(OUT / 'per_layer.png', dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, m in enumerate(MODELS):
    for c, mk in zip(CONDS, ('o', 's', '^')):
        r = [x for x in best if x[0] == m and x[1] == c]
        if r:
            ax[k].plot([str(x[2]) for x in r], [float(x[4]) for x in r], mk + '-', label=CNAME[c])
            for x in r:
                ax[k].annotate(f'L{x[3]}', (str(x[2]), float(x[4])), fontsize=7, xytext=(3, 3), textcoords='offset points')
    ax[k].set_title(f'{MNAME[m]}: best layer PER by SNR'); ax[k].set_xlabel('SNR (dB)'); ax[k].grid(alpha=.3)
ax[0].set_ylabel('PER (%) of the best layer'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'best_layer.png', dpi=150); plt.close(fig)

# console
for m in MODELS:
    print(f'\n{m}: PER % (clean / 20 / 10 / 5 / 0 dB); protocol batch-16 clean PER in brackets')
    for l in LAYERS:
        print(f'  L{l:2d} [{f2(proto[(m, l)]):>5}] ' + '   '.join(
            f'{c[1:]:4s} ' + ' '.join(f2(V[(m, l, c, s)]).rjust(5) or '    -' for s in SNRS) for c in CONDS))
print('\nbest layer (PER) per condition and SNR')
for m in MODELS:
    for c in CONDS:
        r = [x for x in best if x[0] == m and x[1] == c]
        print(f'  {m:14s} {c:6s} ' + '  '.join(f'{x[2]}:L{x[3]}({x[4]}, n={x[5]})' for x in r))
print('\nrho(CCA-phone at that SNR, 100-PER) per condition: clean / 20 / 10 / 5 / 0')
for m in MODELS:
    for c in CONDS:
        r = [x for x in link if x[0] == m and x[1] == c and x[3] == 'phone']
        print(f'  {m:14s} {c:6s} ' + ' '.join((x[5] or '-').rjust(6) for x in r))

# 1 Dec: control _ftc (fine-tuned on clean audio only) and seed 2 of _ftmc (docs/13 §2d) -> controls.csv
EXTRA = {'_ftc': 'fine-tuned below L, clean training', '_ftmc_s2': 'as _ftmc, seed 2'}
ctl = []
for m in MODELS:
    for l in LAYERS:
        for c in ['_rep', '_ftmc'] + list(EXTRA):
            vals = [get(m, l, c, s) for s in SNRS]
            if c in EXTRA and all(v is None for v in vals):
                continue
            ctl.append((m, l, c, *[f2(v) for v in vals]))
w('controls.csv', ('model', 'layer', 'condition', *[f'PER_{s}' for s in SNRS]), [r for r in ctl if any(x[0] == r[0] and x[1] == r[1] and x[2] in EXTRA for x in ctl)])
print('\ncontrols: PER % clean / 20 / 10 / 5 / 0 dB (_ftc = fine-tuned on clean audio; _ftmc_s2 = seed 2)')
for r in ctl:
    if any(x[0] == r[0] and x[1] == r[1] and x[2] in EXTRA for x in ctl):
        print(f'  {r[0]:14s} L{r[1]:2d} {r[2]:9s} ' + ' '.join((v or '-').rjust(6) for v in r[3:]))
