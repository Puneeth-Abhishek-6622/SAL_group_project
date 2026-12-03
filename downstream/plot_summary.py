"""Figures from downstream/summary/*.csv and the CCA result tables (23 Nov 2026). Run summarize.py first.
  downstream/summary/plots/fig6_cca_vs_task.png    paper Fig. 6: CCA-word vs task score, one point per layer
  downstream/summary/plots/fig7_best_vs_all.png    paper Fig. 7: best single layer vs all-layers weighted sum
  downstream/summary/plots/noise_downstream.png    task score per layer at clean / 20 / 10 / 5 / 0 dB
  downstream/summary/plots/noise_peak.png          best-layer score vs SNR, per task and model
  layerwise_cca/results/plots/noise_cca.png        phone / word CCA per layer at clean / 20 / 10 / 5 / 0 dB
Usage: python downstream/plot_summary.py   (env puneeth-experiments; through on_cair.sh on the cair server)"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

W = Path('/mnt/storage/puneeth/sal_project_experiments')
SUM, CCA = W / 'downstream' / 'summary', W / 'layerwise_cca' / 'results'
P = SUM / 'plots'; P.mkdir(exist_ok=True)
TASKS = ['pr', 'asr', 'slurp_scenario', 'slurp_action']
TNAME = {'pr': 'PR (100 - PER)', 'asr': 'ASR (100 - WER)', 'slurp_scenario': 'SLURP-scenario acc.', 'slurp_action': 'SLURP-action acc.'}
MODELS = ['wav2vec2_base', 'hubert_base', 'wav2vec2_large', 'hubert_large']
MNAME = {'wav2vec2_base': 'wav2vec2-base', 'hubert_base': 'HuBERT-base', 'wav2vec2_large': 'wav2vec2-large', 'hubert_large': 'HuBERT-large'}
COL = {'wav2vec2_base': '#1f77b4', 'hubert_base': '#d62728', 'wav2vec2_large': '#17becf', 'hubert_large': '#ff7f0e'}
SNRS = [None, 20, 10, 5, 0]
SCOL = {None: 'black', 20: '#2c7bb6', 10: '#abd9e9', 5: '#fdae61', 0: '#d7191c'}
slab = lambda s: 'clean' if s is None else f'{s} dB'
hb = lambda t, v: 100 - v if t in ('pr', 'asr') else v

res = defaultdict(dict)   # (task, model) -> layer -> value (higher is better)
for r in csv.DictReader(open(SUM / 'downstream_results.csv')):
    if r['value_percent'] and r['task'] in TASKS:
        res[(r['task'], r['model'])][r['layer']] = hb(r['task'], float(r['value_percent']))
noise = defaultdict(dict)  # (task, model, snr) -> layer -> value
for r in csv.DictReader(open(SUM / 'noise_results.csv')):
    noise[(r['task'], r['model'], int(r['snr_db']))][r['layer']] = hb(r['task'], float(r['value_percent']))


def cca(exp, model, snr=None):
    f = CCA / exp / (f'{model}.csv' if snr is None else f'{model}__awgn{snr}.csv')
    if not f.exists():
        return {}
    return {r['stage'].removeprefix('layer_'): float(r['mean_pwcca']) for r in csv.DictReader(open(f)) if r['stage'].startswith('layer_')}


single = lambda d: {l: v for l, v in d.items() if l.isdigit()}

# Fig. 6: CCA-word vs task score
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, t in zip(ax, TASKS):
    for m in MODELS:
        c, d = cca('word', m), single(res.get((t, m), {}))
        ls = [l for l in d if l in c]
        a.scatter([c[l] for l in ls], [d[l] for l in ls], s=18, color=COL[m], label=MNAME[m])
    a.set_title(TNAME[t]); a.set_xlabel('CCA-word'); a.grid(alpha=.3)
ax[0].set_ylabel('task score (%)'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(P / 'fig6_cca_vs_task.png', dpi=150); plt.close(fig)

# Fig. 7: best single layer vs all-layers
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
for a, t in zip(ax, TASKS):
    ms = [m for m in MODELS if res.get((t, m))]
    best = [max(single(res[(t, m)]).values()) for m in ms]
    allv = [res[(t, m)].get('all', 0) for m in ms]
    x = range(len(ms))
    a.bar([i - .2 for i in x], best, .4, label='best single layer', color='#4c72b0')
    a.bar([i + .2 for i in x], allv, .4, label='all layers (weighted sum)', color='#dd8452')
    a.set_xticks(list(x)); a.set_xticklabels([MNAME[m] for m in ms], rotation=20, fontsize=8); a.set_title(TNAME[t])
ax[0].set_ylabel('task score (%)'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(P / 'fig7_best_vs_all.png', dpi=150); plt.close(fig)

# Noise: CCA per layer
fig, ax = plt.subplots(2, 4, figsize=(16, 7), sharey='row')
for i, exp in enumerate(['phone', 'word']):
    for j, m in enumerate(MODELS):
        for s in SNRS:
            c = cca(exp, m, s)
            ls = sorted(c, key=int)
            ax[i, j].plot([int(l) for l in ls], [c[l] for l in ls], color=SCOL[s], label=slab(s))
        ax[i, j].set_title(f'{MNAME[m]}: CCA-{exp}'); ax[i, j].grid(alpha=.3)
        ax[1, j].set_xlabel('layer')
ax[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(CCA / 'plots' / 'noise_cca.png', dpi=150); plt.close(fig)

# Noise: downstream per layer
fig, ax = plt.subplots(4, 4, figsize=(16, 13))
for i, t in enumerate(TASKS):
    for j, m in enumerate(MODELS):
        a = ax[i, j]
        for s in SNRS:
            d = single(res.get((t, m), {}) if s is None else noise.get((t, m, s), {}))
            if s is not None and not d:
                continue
            ls = sorted(d, key=int)
            a.plot([int(l) for l in ls], [d[l] for l in ls], 'o-', ms=3, color=SCOL[s], label=slab(s))
        if not noise.get((t, m, 20)):
            a.text(.5, .5, 'no noise test\n(checkpoints on old server)', transform=a.transAxes, ha='center', fontsize=8, color='grey')
        a.set_title(f'{MNAME[m]}: {TNAME[t]}', fontsize=9); a.grid(alpha=.3)
ax[0, 2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(P / 'noise_downstream.png', dpi=150); plt.close(fig)

# Noise: best layer vs SNR (higher is better)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
xs = ['clean', '20', '10', '5', '0']
for a, t in zip(ax, TASKS):
    for m in MODELS:
        if not noise.get((t, m, 20)):
            continue
        ys = [max(single(res[(t, m)]).values())] + [max(single(noise.get((t, m, s), {})).values() or [float('nan')]) for s in SNRS[1:]]
        a.plot(xs, ys, 'o-', color=COL[m], label=MNAME[m])
    a.set_title(TNAME[t] + ', best layer'); a.set_xlabel('SNR (dB)'); a.grid(alpha=.3)
ax[0].set_ylabel('task score (%)'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(P / 'noise_peak.png', dpi=150); plt.close(fig)
print('written:', *sorted(p.name for p in P.glob('*.png')), 'and', CCA / 'plots' / 'noise_cca.png')
