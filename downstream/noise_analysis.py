"""Noise analysis (28 Nov 2026) from the existing results: layer-wise CCA on AWGN dev-clean (layerwise_cca/results,
clean + 20/10/5/0 dB) and clean-trained probes tested on AWGN test sets (downstream/summary/noise_results.csv).
Run downstream/summarize.py first. Writes downstream/summary/noise/:
  cca_retention.csv       per model, CCA type, SNR, layer: noisy / clean PWCCA
  cca_peaks.csv           per model, CCA type, SNR: peak layer, peak value, mean over layers, retention of the mean
  task_retention.csv      per task, model, SNR, layer: noisy / clean score (higher-is-better scale)
  best_layer_shift.csv    per task, model, SNR: best layer and its score; best clean layer's score at that SNR
  retention_link.csv      per task, model, SNR, CCA type: Spearman over layers between CCA retention and task retention
  clean_cca_predicts.csv  per task, model, SNR, CCA type: Spearman between CLEAN CCA and the NOISY task score
  snr50.csv               per task, model, layer: SNR (dB, interpolated) where the score falls to half of clean
  model_robustness.csv    per task and model: best-layer retention at 20/10/5/0 dB
and figures cca_retention.png, best_layer_shift.png, retention_link.png.
Usage: python downstream/noise_analysis.py   (env puneeth-experiments; through on_cair.sh on the cair server)"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

W = Path('/mnt/storage/puneeth/sal_project_experiments')
SUM, CCA = W / 'downstream' / 'summary', W / 'layerwise_cca' / 'results'
OUT = SUM / 'noise'; OUT.mkdir(exist_ok=True)
MODELS = ['wav2vec2_base', 'hubert_base', 'wav2vec2_large', 'hubert_large']
MNAME = {'wav2vec2_base': 'wav2vec2-base', 'hubert_base': 'HuBERT-base', 'wav2vec2_large': 'wav2vec2-large', 'hubert_large': 'HuBERT-large'}
TASKS = ['pr', 'asr', 'slurp_scenario', 'slurp_action']
SNRS = [20, 10, 5, 0]
EXPS = ['phone', 'word', 'mel']
hb = lambda t, v: 100 - v if t in ('pr', 'asr') else v


def cca(exp, model, snr=None):
    f = CCA / exp / (f'{model}.csv' if snr is None else f'{model}__awgn{snr}.csv')
    if not f.exists():
        return {}
    return {int(r['stage'][6:]): float(r['mean_pwcca']) for r in csv.DictReader(open(f)) if r['stage'].startswith('layer_')}


clean = defaultdict(dict); noisy = defaultdict(dict)
for r in csv.DictReader(open(SUM / 'downstream_results.csv')):
    if r['value_percent'] and r['task'] in TASKS and r['layer'].isdigit():
        clean[(r['task'], r['model'])][int(r['layer'])] = hb(r['task'], float(r['value_percent']))
for r in csv.DictReader(open(SUM / 'noise_results.csv')):
    if r['layer'].isdigit():
        noisy[(r['task'], r['model'], int(r['snr_db']))][int(r['layer'])] = hb(r['task'], float(r['value_percent']))
w = lambda name, head, rows: csv.writer(open(OUT / name, 'w', newline='')).writerows([head] + rows)
f3 = lambda x: '' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.3f}'
rho = lambda a, b: spearmanr(a, b).statistic if len(a) >= 4 else float('nan')

# 1. CCA retention and peaks
ret, peaks = [], []
for m in MODELS:
    for e in EXPS:
        c0 = cca(e, m)
        if not c0:
            continue
        for s in [None] + SNRS:
            c = c0 if s is None else cca(e, m, s)
            if not c:
                continue
            pk = max(c, key=c.get)
            peaks.append((m, e, 'clean' if s is None else s, pk, f3(c[pk]), f3(np.mean(list(c.values()))),
                          f3(np.mean(list(c.values())) / np.mean(list(c0.values())))))
            if s is not None:
                ret += [(m, e, s, l, f3(c[l] / c0[l])) for l in sorted(c) if l in c0 and c0[l] > 0]
w('cca_retention.csv', ('model', 'cca', 'snr_db', 'layer', 'retention'), ret)
w('cca_peaks.csv', ('model', 'cca', 'snr', 'peak_layer', 'peak_pwcca', 'mean_pwcca', 'mean_retention'), peaks)

# 2-6. downstream
tret, shift, link, cpred, s50, rob = [], [], [], [], [], []
for t in TASKS:
    for m in MODELS:
        c0 = clean.get((t, m), {})
        if not c0 or not noisy.get((t, m, 20)):
            continue
        best0 = max(c0, key=c0.get)
        shift.append((t, m, 'clean', best0, f3(c0[best0]), f3(c0[best0])))
        rrow = [t, m]
        for s in SNRS:
            n = noisy.get((t, m, s), {})
            ls = sorted(l for l in n if l in c0 and c0[l] > 0)
            if not ls:
                continue
            tr = {l: n[l] / c0[l] for l in ls}
            tret += [(t, m, s, l, f3(tr[l])) for l in ls]
            bn = max(ls, key=n.get)
            shift.append((t, m, s, bn, f3(n[bn]), f3(n.get(best0))))
            rrow.append(f3(n[bn] / c0[best0]))
            for e in ('phone', 'word'):
                cc0, ccs = cca(e, m), cca(e, m, s)
                l2 = [l for l in ls if l in cc0 and l in ccs]
                link.append((t, m, s, e, len(l2), f3(rho([ccs[l] / cc0[l] for l in l2], [tr[l] for l in l2]))))
                cpred.append((t, m, s, e, len(l2), f3(rho([cc0[l] for l in l2], [n[l] for l in l2])),
                              f3(rho([ccs[l] for l in l2], [n[l] for l in l2]))))
        rob.append(tuple(rrow))
        for l in sorted(c0):   # SNR where the score halves (linear in dB between the measured SNRs)
            if c0[l] <= 0:
                continue
            pts = [(s, noisy.get((t, m, s), {}).get(l, np.nan) / c0[l]) for s in SNRS]
            if any(np.isnan(r) for _, r in pts):
                continue
            if pts[0][1] < .5:
                s50.append((t, m, l, '> 20')); continue
            val = '< 0'
            for (sa, ra), (sb, rb) in zip(pts, pts[1:]):
                if ra >= .5 > rb:
                    val = f'{sa - (sa - sb) * (ra - .5) / (ra - rb):.1f}'; break
            s50.append((t, m, l, val))
w('task_retention.csv', ('task', 'model', 'snr_db', 'layer', 'retention'), tret)
w('best_layer_shift.csv', ('task', 'model', 'snr', 'best_layer', 'best_score', 'score_of_clean_best_layer'), shift)
w('retention_link.csv', ('task', 'model', 'snr_db', 'cca', 'n_layers', 'rho_cca_retention_vs_task_retention'), link)
w('clean_cca_predicts.csv', ('task', 'model', 'snr_db', 'cca', 'n_layers', 'rho_clean_cca_vs_noisy_task', 'rho_noisy_cca_vs_noisy_task'), cpred)
w('snr50.csv', ('task', 'model', 'layer', 'snr_db_half_score'), s50)
w('model_robustness.csv', ('task', 'model', 'best_retention_20', 'best_retention_10', 'best_retention_5', 'best_retention_0'), rob)

# figures
SC = {20: '#2c7bb6', 10: '#abd9e9', 5: '#fdae61', 0: '#d7191c'}
fig, ax = plt.subplots(3, 4, figsize=(16, 10), sharey=True)
for i, e in enumerate(EXPS):
    for j, m in enumerate(MODELS):
        for s in SNRS:
            r = [(int(x[3]), float(x[4])) for x in ret if x[0] == m and x[1] == e and x[2] == s]
            if r:
                ax[i, j].plot(*zip(*r), color=SC[s], label=f'{s} dB')
        ax[i, j].set_title(f'{MNAME[m]}: CCA-{e} retention', fontsize=9); ax[i, j].grid(alpha=.3)
ax[0, 0].legend(fontsize=8); [a.set_xlabel('layer') for a in ax[2]]
fig.tight_layout(); fig.savefig(OUT / 'cca_retention.png', dpi=150); plt.close(fig)

pairs = sorted({(x[0], x[1]) for x in shift})
fig, ax = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3.4), squeeze=False)
for a, (t, m) in zip(ax[0], pairs):
    r = [x for x in shift if x[0] == t and x[1] == m]
    a.plot(range(len(r)), [x[3] for x in r], 'o-')
    a.set_xticks(range(len(r))); a.set_xticklabels([str(x[2]) for x in r], fontsize=8)
    a.set_title(f'{MNAME[m]}\n{t}', fontsize=8); a.set_xlabel('SNR (dB)'); a.grid(alpha=.3)
ax[0, 0].set_ylabel('best layer')
fig.tight_layout(); fig.savefig(OUT / 'best_layer_shift.png', dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, e in enumerate(('phone', 'word')):
    for (t, m) in pairs:
        r = [x for x in link if x[0] == t and x[1] == m and x[3] == e and x[5]]
        ax[k].plot([str(x[2]) for x in r], [float(x[5]) for x in r], 'o-', label=f'{MNAME[m]} {t}')
    ax[k].axhline(0, color='grey', lw=.8); ax[k].set_title(f'rho(CCA-{e} retention, task retention) over layers')
    ax[k].set_xlabel('SNR (dB)'); ax[k].grid(alpha=.3)
ax[1].legend(fontsize=7, loc='lower left')
fig.tight_layout(); fig.savefig(OUT / 'retention_link.png', dpi=150); plt.close(fig)

# console summary
print('CCA peak layer / mean retention (clean, 20, 10, 5, 0 dB)')
for m in MODELS:
    for e in EXPS:
        r = [x for x in peaks if x[0] == m and x[1] == e]
        print(f'  {m:15s} {e:5s} ' + '  '.join(f'L{x[3]}/{x[6]}' for x in r))
print('\nbest layer (score) by SNR; [score of the clean-best layer]')
for (t, m) in pairs:
    r = [x for x in shift if x[0] == t and x[1] == m]
    print(f'  {t:15s} {m:15s} ' + '  '.join(f'{x[2]}:L{x[3]}({float(x[4]):.1f})[{float(x[5]):.1f}]' if x[5] else f'{x[2]}:L{x[3]}' for x in r))
print('\nrho(CCA retention, task retention) phone/word at 20, 10, 5, 0 dB')
for (t, m) in pairs:
    g = lambda e: ' '.join((next((x[5] for x in link if x[:4] == (t, m, s, e)), '') or '-').rjust(6) for s in SNRS)
    print(f'  {t:15s} {m:15s} phone {g("phone")}   word {g("word")}')
print('\nrho(clean CCA-word, noisy task) vs rho(noisy CCA-word, noisy task) at 20, 10, 5, 0 dB')
for (t, m) in pairs:
    r = [x for x in cpred if x[0] == t and x[1] == m and x[3] == 'word']
    print(f'  {t:15s} {m:15s} ' + '  '.join(f'{x[5]}/{x[6]}' for x in r))
print('\nbest-layer retention (noisy best / clean best) at 20, 10, 5, 0 dB')
for x in rob:
    print(f'  {x[0]:15s} {x[1]:15s} ' + ' '.join(v.rjust(6) for v in x[2:]))
