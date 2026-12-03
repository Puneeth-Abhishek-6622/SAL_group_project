"""Compare our results with the values extracted from the paper's figures (figs1-4, fig5, fig6, fig7 CSVs) and with the
authors' released code run on our server (reference/layerwise-analysis/logs). Writes paper/compare_*.csv and prints a
summary. Usage: python paper/compare_paper.py (env puneeth-experiments; through on_cair.sh)"""
import csv
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
CCA, OFF = os.path.join(W, 'layerwise_cca', 'results'), os.path.join(W, 'reference', 'layerwise-analysis', 'logs')
# paper (model, panel) -> ours, authors' code
MAP = {('W2V2', 'small'): ('wav2vec2_base', 'wav2vec_small'), ('HuBERT', 'small'): ('hubert_base', 'hubert_small'),
       ('rand-init', 'small'): ('wav2vec2_base_randinit', 'randominit_small'),
       ('W2V2', 'large'): ('wav2vec2_large', 'wav2vec_vox'), ('HuBERT', 'large'): ('hubert_large', 'hubert_large')}
NAME = {'wav2vec2_base': 'wav2vec2-base', 'hubert_base': 'HuBERT-base', 'wav2vec2_base_randinit': 'rand-init (base)',
        'wav2vec2_large': 'wav2vec2-large', 'hubert_large': 'HuBERT-large'}
OFFFILE = {'intra': 'cca-wrt-layer0', 'mel': 'cca_mel', 'phone': 'cca_phone', 'word': 'cca_word'}


def stage_ours(st):
    return ('cnn_' + st[1:]) if st[0] == 'C' else 'layer_' + st[1:]


def stage_off(st):
    return st if st[0] in 'CT' else st[1:]


paper = defaultdict(dict)
for r in csv.DictReader(open(os.path.join(HERE, 'figs1-4_values.csv'))):
    paper[(r['analysis'], r['model'], r['panel'])][r['stage']] = float(r['value'])

rows, summ = [], []
for (exp, pm, size), pv in sorted(paper.items()):
    if (pm, size) not in MAP:
        continue
    ours_name, off_name = MAP[(pm, size)]
    ours = {r['stage']: float(r['mean_pwcca']) for r in csv.DictReader(open(os.path.join(CCA, exp, ours_name + '.csv')))}
    off = defaultdict(list)
    for s in (1, 2, 3):
        for k, v in json.load(open(os.path.join(OFF, f'librispeech_{off_name}', f'{OFFFILE[exp]}_dev-clean_sample{s}.json'))).items():
            off[k].append(v)
    off = {k: np.mean(v) for k, v in off.items()}
    if exp == 'mel':     # the paper's mel x labels are C1-C7 then T1..; the transformer stages = layer_n
        pass
    st = [s for s in pv if stage_ours(s) in ours]
    p = np.array([pv[s] for s in st]); o = np.array([ours[stage_ours(s)] for s in st])
    a = np.array([off.get(stage_off(s), np.nan) for s in st])
    for s, x, y, z in zip(st, p, o, a):
        rows.append((NAME[ours_name], exp, s, f'{x:.3f}', f'{y:.3f}', f'{z:.3f}', f'{y - x:+.3f}', f'{z - x:+.3f}'))
    peak = lambda v: st[int(np.nanargmax(v))]
    summ.append((NAME[ours_name], exp, len(st), f'{np.mean(o - p):+.3f}', f'{np.max(np.abs(o - p)):.3f}',
                 f'{np.nanmean(a - p):+.3f}', f'{np.nanmax(np.abs(a - p)):.3f}',
                 f'{spearmanr(p, o).statistic:.3f}', peak(p), peak(o), peak(a)))
w = lambda n, h, d: csv.writer(open(os.path.join(HERE, n), 'w', newline='')).writerows([h] + d)
w('compare_cca_layers.csv', ('model', 'analysis', 'stage', 'paper', 'ours', 'authors_code', 'ours_minus_paper', 'code_minus_paper'), rows)
w('compare_cca_summary.csv', ('model', 'analysis', 'n_stages', 'mean_ours_minus_paper', 'max_abs_ours_minus_paper',
                              'mean_code_minus_paper', 'max_abs_code_minus_paper', 'spearman_paper_vs_ours',
                              'peak_paper', 'peak_ours', 'peak_code'), summ)
print('CCA: model, analysis, n, mean(ours-paper), max|ours-paper|, mean(code-paper), max|code-paper|, rho(curves), peak paper/ours/code')
for s in summ:
    print('  ' + ' | '.join(str(x) for x in s))

# ---- downstream: ours (downstream_results.csv, error % or acc %) vs paper Figs. 5-7 ----
ours_ds = defaultdict(dict)
for r in csv.DictReader(open(os.path.join(W, 'downstream', 'summary', 'downstream_results.csv'))):
    if r['value_percent']:
        ours_ds[(r['task'], r['model'])][r['layer']] = float(r['value_percent'])
TASK7 = {'ASR (100 - WER)': 'asr', 'PR (100 - PER)': 'pr', 'SLURP scenario (ACC)': 'slurp_scenario', 'IC (ACC)': None}
MOD = {'wav2vec2-base': 'wav2vec2_base', 'HuBERT-base': 'hubert_base', 'wav2vec2-large': 'wav2vec2_large', 'HuBERT-large': 'hubert_large'}
f7 = []
print('\nFig. 7 best layer and scores (error-rate tasks shown as error %): paper vs ours')
for r in csv.DictReader(open(os.path.join(HERE, 'fig7_values.csv'))):
    t = TASK7[r['task']]; err = t in ('asr', 'pr')
    pb, pa = float(r['best_layer_score']), float(r['all_layers_score'])
    if err:
        pb, pa = 100 - pb, 100 - pa
    if t is None:
        f7.append((r['task'], r['model'], r['best_layer'], f'{pb:.2f}', f'{pa:.2f}', 'not run', '', ''))
        continue
    d = ours_ds[(t, MOD[r['model']])]
    single = {k: v for k, v in d.items() if k.isdigit()}
    ob = (min if err else max)(single, key=single.get)
    oa = d.get('all_norm', d.get('all')) if MOD[r['model']] == 'wav2vec2_large' and t != 'pr' else d.get('all')
    f7.append((r['task'], r['model'], r['best_layer'], f'{pb:.2f}', f'{pa:.2f}', 'T' + ob, f'{single[ob]:.2f}', f'{oa:.2f}'))
    print(f'  {r["task"]:22s} {r["model"]:15s} paper {r["best_layer"]:4s} {pb:6.2f} / all {pa:6.2f}   ours T{ob:3s} {single[ob]:6.2f} / all {oa:6.2f}')
w('compare_fig7.csv', ('task', 'model', 'paper_best_layer', 'paper_best_score', 'paper_all_layers', 'ours_best_layer',
                       'ours_best_score', 'ours_all_layers'), f7)

TASK6 = {'SLURP-scenario acc': ('slurp_scenario', False), 'IC acc': (None, False), 'PR 100-PER': ('pr', True), 'ASR 100-WER': ('asr', True)}
f6 = []
print('\nFig. 6 per-layer task scores (error % for PR/ASR): paper vs ours')
for r in csv.DictReader(open(os.path.join(HERE, 'fig6_values.csv'))):
    t, err = TASK6[r['task']]
    pv = 100 - float(r['task_score']) if err else float(r['task_score'])
    ov = ours_ds.get((t, MOD[r['model']]), {}).get(r['layer']) if t else None
    f6.append((r['model'], r['task'].replace('100-', ''), r['layer'], f'{pv:.2f}', '' if ov is None else f'{ov:.2f}'))
w('compare_fig6.csv', ('model', 'task', 'layer', 'paper', 'ours'), f6)
for m in sorted({x[0] for x in f6}):
    rr = sorted([x for x in f6 if x[0] == m], key=lambda x: int(x[2]))
    print(f'  {m:15s} {rr[0][1]:15s} ' + ' '.join(f'L{x[2]}:{x[3]}/{x[4] or "-"}' for x in rr))

f5 = []
SP = {}
for r in csv.DictReader(open(os.path.join(W, 'downstream', 'summary', 'spearman.csv'))):
    SP[(r[list(r)[0]], r[list(r)[1]], r[list(r)[2]])] = r
print('\nFig. 5 rho (phone / word): paper vs ours')
TASK5 = {'PR': 'pr', 'ASR': 'asr', 'SLURP': 'slurp_scenario', 'IC': None}
for r in csv.DictReader(open(os.path.join(HERE, 'fig5_values.csv'))):
    t = TASK5[r['task']]; m = MOD[r['model']]
    op = SP.get((t, m, 'phone')); ow = SP.get((t, m, 'word'))
    get = lambda x: '' if x is None else f"{float(list(x.values())[4]):.3f}"
    f5.append((r['model'], r['task'], r['rho_cca_phone'], r['rho_cca_word'], get(op) if t else 'not run', get(ow) if t else 'not run'))
    print(f'  {r["model"]:15s} {r["task"]:6s} paper {r["rho_cca_phone"]:>5s} / {r["rho_cca_word"]:>5s}   ours {f5[-1][4]:>6s} / {f5[-1][5]:>6s}')
w('compare_fig5.csv', ('model', 'task', 'paper_rho_phone', 'paper_rho_word', 'ours_rho_phone', 'ours_rho_word'), f5)
