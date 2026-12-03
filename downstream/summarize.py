"""Collect downstream test metrics and correlate them with layer-wise CCA (paper Sec. 5.3).

Writes to downstream/summary/:
  downstream_results.csv  task, model, layer, metric, value_percent (clean test; layer "<n>_norm" = rerun with
                          LayerNorm-ed features; "<n>_cmvn" = per-utterance mean/variance normalisation per dimension; task "slurp_scenario_50k" = gap G3, wav2vec2-base trained to 50k steps)
  spearman.csv            Spearman rho over the single layers between phone / word CCA and the downstream score
                          (error rates turned into 100 - error so that higher is better). n_layers = layers used.
                          rho_norm: the same with a layer's _norm rerun in place of its failed raw run (blank if none).
  noise_results.csv       task, model, layer, snr_db, value_percent (clean probes tested on AWGN, results_noise/)
  spearman_noise.csv      per SNR: rho between the CCA computed on that SNR's audio and the task score at that SNR
Base models use layers 0-12 as before (unchanged numbers); large models use the layers that were run (9-10).
Usage: python downstream/summarize.py   (env puneeth-experiments; through on_cair.sh on the cair server)
"""
import csv
import math
import re
from pathlib import Path

from scipy.stats import spearmanr

W = Path('/mnt/storage/puneeth/sal_project_experiments')
D = W / 'downstream'
RES, LONG, NOISE = D / 'results', D / 'results_long', D / 'results_noise'
CCA, OUT = W / 'layerwise_cca' / 'results', D / 'summary'
TASKS = {'pr': ('test per', 'PER'), 'asr': ('test-clean wer', 'WER'),
         'slurp_scenario': ('test acc', 'accuracy'), 'slurp_action': ('test acc', 'accuracy')}
MODELS = ['wav2vec2_base', 'hubert_base', 'wav2vec2_large', 'hubert_large']
SNRS = [20, 10, 5, 0]


def layers_of(model):
    if model.endswith('_base'):
        return [str(l) for l in range(13)]
    # large: the single layers that were run for any task (9-10, more once gap G2 runs exist)
    ls = {p.name.removeprefix('layer_') for p in RES.glob(f'*/{model}/layer_*')}
    return sorted((l for l in ls if l.isdigit()), key=int)


def parse(f, task):
    if not f.exists():
        return None
    m = re.search(rf'^{TASKS[task][0]}: ([0-9.eE+-]+)', f.read_text(), re.M)
    if not m:
        return None
    v = float(m.group(1))
    return v * 100 if task == 'pr' or task.startswith('slurp') else v   # all in %


def higher_better(task, v):
    return v if TASKS[task][1] == 'accuracy' else 100 - v


def cca(exp, model, snr=None):
    f = CCA / exp / (f'{model}.csv' if snr is None else f'{model}__awgn{snr}.csv')
    if not f.exists():
        return None
    with open(f) as fh:
        return {r['stage'].removeprefix('layer_'): float(r['mean_pwcca']) for r in csv.DictReader(fh)}


def rho(c, vals, task):
    ls = [l for l, v in vals.items() if v is not None and l in c]
    if len(ls) < 3:
        return len(ls), float('nan')
    return len(ls), spearmanr([c[l] for l in ls], [higher_better(task, vals[l]) for l in ls]).statistic


def fmt(x):
    return '' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.3f}'


def main():
    OUT.mkdir(exist_ok=True)
    rows, rhos, nrows, nrhos = [], [], [], []
    sets = [(t, m, RES, t) for t in TASKS for m in MODELS] + [('slurp_scenario', 'wav2vec2_base', LONG, 'slurp_scenario_50k')]
    for task, model, root, label in sets:
        if not (root / task / model).exists():
            continue
        single = {l: parse(root / task / model / f'layer_{l}' / 'test_result.txt', task) for l in layers_of(model)}
        allv = parse(root / task / model / 'layer_all' / 'test_result.txt', task)
        norm = {l: parse(root / task / model / f'layer_{l}_norm' / 'test_result.txt', task) for l in layers_of(model) + ['all']}
        rows += [(label, model, l, TASKS[task][1], f'{v:.2f}' if v is not None else '') for l, v in single.items()]
        rows.append((label, model, 'all', TASKS[task][1], f'{allv:.2f}' if allv is not None else ''))
        rows += [(label, model, f'{l}_norm', TASKS[task][1], f'{v:.2f}') for l, v in norm.items() if v is not None]
        cmvn = {l: parse(root / task / model / f'layer_{l}_cmvn' / 'test_result.txt', task) for l in layers_of(model)}
        rows += [(label, model, f'{l}_cmvn', TASKS[task][1], f'{v:.2f}') for l, v in cmvn.items() if v is not None]
        subst = {l: (norm[l] if norm.get(l) is not None else v) for l, v in single.items()}
        for exp in ('phone', 'word'):
            c = cca(exp, model)
            n, r = rho(c, single, task)
            rn = rho(c, subst, task)[1] if subst != single else None
            rhos.append((label, model, exp, n, fmt(r), fmt(rn)))
        if root is not RES:
            continue
        for snr in SNRS:   # downstream under noise
            nv = {l: parse(NOISE / task / model / f'layer_{l}' / f'awgn{snr}.txt', task) for l in layers_of(model) + ['all']}
            nrows += [(task, model, l, snr, f'{v:.2f}') for l, v in nv.items() if v is not None]
            nv.pop('all')
            if not any(v is not None for v in nv.values()):
                continue
            for exp in ('phone', 'word'):
                c = cca(exp, model, snr)
                if c is not None:
                    n, r = rho(c, nv, task)
                    nrhos.append((task, model, exp, snr, n, fmt(r)))
    w = lambda name, head, data: csv.writer(open(OUT / name, 'w', newline='')).writerows([head] + data)
    w('downstream_results.csv', ('task', 'model', 'layer', 'metric', 'value_percent'), rows)
    w('spearman.csv', ('task', 'model', 'cca', 'n_layers', 'spearman_rho', 'rho_norm'), rhos)
    w('noise_results.csv', ('task', 'model', 'layer', 'snr_db', 'value_percent'), nrows)
    w('spearman_noise.csv', ('task', 'model', 'cca', 'snr_db', 'n_layers', 'spearman_rho'), nrhos)
    # console tables
    for task, model, _, label in sets:
        r = [x for x in rows if x[0] == label and x[1] == model]
        if r:
            print(f'{label:18s} {model:15s} ' + ' '.join(f'{x[2]}={x[4] or "-"}' for x in r))
    print('\nSpearman rho, CCA-phone / CCA-word vs task (clean; [with _norm reruns])')
    for label, model, exp, n, r, rn in rhos:
        if exp == 'phone':
            word = next(x for x in rhos if x[:3] == (label, model, 'word'))
            print(f'{label:18s} {model:15s} n={n:2d}  {r} / {word[4]}' + (f'   [{rn} / {word[5]}]' if rn else ''))
    print('\nSpearman rho under noise, CCA-phone / CCA-word at the same SNR (20 / 10 / 5 / 0 dB)')
    for task in TASKS:
        for model in MODELS:
            p = [x for x in nrhos if x[:2] == (task, model)]
            if p:
                g = lambda e: ' '.join(next((x[5] for x in p if x[2] == e and x[3] == s), '-').rjust(6) for s in SNRS)
                print(f'{task:15s} {model:15s} phone {g("phone")}   word {g("word")}')


if __name__ == '__main__':
    main()
