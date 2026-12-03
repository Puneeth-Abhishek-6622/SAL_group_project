"""Paper Sec. 5.3, last paragraph: Spearman rho between the learned all-layers weights (softmax of the s3prl
Featurizer weights in each layer_all dev-best checkpoint) and the single-layer task scores, per (task, model);
compared with the CCA-word rho. Large models (23 Nov): 25 weights, rho over the layers that were run (8-9).
Rows whose all-layers run did not train (test score marked FAILED) are kept but left out of the mean.
Writes downstream/summary/layer_weights.csv.  Env: s3prl-downstream. Run summarize.py first."""
import csv
from pathlib import Path

import torch
from scipy.stats import spearmanr

RUNS = Path('/home/spl-domain/puneeth_fastdata/downstream_runs')
SUM = Path('/mnt/storage/puneeth/sal_project_experiments/downstream/summary')
BEST = {'asr': 'dev-clean-best.ckpt'}
res = {(r['task'], r['model'], r['layer']): r['value_percent'] for r in csv.DictReader(open(SUM / 'downstream_results.csv'))}
rho_cca = {(r['task'], r['model']): r['spearman_rho'] for r in csv.DictReader(open(SUM / 'spearman.csv')) if r['cca'] == 'word'}
prev = {}   # rows computed earlier (old server) for checkpoints that are not on this machine
if (SUM / 'layer_weights.csv').exists():
    for r in csv.DictReader(open(SUM / 'layer_weights.csv')):
        w_prev = r.get('softmax_weights_from_L0') or r.get('softmax_weights_L0_to_L12')
        prev[(r['task'], r['model'])] = (r['task'], r['model'], r.get('n_layers', '13'), r['rho_weights_vs_task'],
                                         r['rho_cca_word_vs_task'], r.get('all_layers_run', 'ok'), w_prev)
out = []
for task in ('pr', 'asr', 'slurp_scenario', 'slurp_action'):
    for model in ('wav2vec2_base', 'hubert_base', 'wav2vec2_large', 'hubert_large'):
        ck_f = RUNS / task / model / 'layer_all' / BEST.get(task, 'dev-best.ckpt')
        if not ck_f.exists():
            if (task, model) in prev:
                p = prev[(task, model)]; out.append(p[:4] + (rho_cca[(task, model)],) + p[5:])
                print(f'{task:15s} {model:14s} n={p[2]:>2} rho(weights, task)={p[3]}  rho(CCA-word, task)={rho_cca[(task, model)]}  (weights from earlier run, checkpoint not here)')
            else:
                print(f'{task:15s} {model:14s} no layer_all checkpoint here')
            continue
        ck = torch.load(ck_f, map_location='cpu', weights_only=False)
        w = torch.softmax(ck['Featurizer']['weights'].float(), 0).tolist()
        ls = [l for l in range(len(w)) if res.get((task, model, str(l)))]
        score = [float(res[(task, model, str(l))]) for l in ls]
        if task in ('pr', 'asr'):
            score = [100 - s for s in score]
        r = spearmanr([w[l] for l in ls], score).statistic
        allv = float(res[(task, model, 'all')]) if res.get((task, model, 'all')) else None
        best_single = max(score)
        all_hb = (100 - allv if task in ('pr', 'asr') else allv) if allv is not None else None
        status = 'FAILED' if all_hb is not None and all_hb < min(score) else 'ok'
        out.append((task, model, len(ls), f'{r:.3f}', rho_cca[(task, model)], status, ' '.join(f'{x:.3f}' for x in w)))
        print(f'{task:15s} {model:14s} n={len(ls):2d} rho(weights, task)={r:.3f}  rho(CCA-word, task)={rho_cca[(task, model)]}'
              f'  argmax w = L{max(range(len(w)), key=w.__getitem__)}  all-layers {status}')
with open(SUM / 'layer_weights.csv', 'w', newline='') as f:
    csv.writer(f).writerows([('task', 'model', 'n_layers', 'rho_weights_vs_task', 'rho_cca_word_vs_task', 'all_layers_run',
                              'softmax_weights_from_L0')] + out)
for group, sel in (('base', '_base'), ('large', '_large'), ('all', '')):
    o = [x for x in out if sel in x[1] and x[5] == 'ok']
    if o:
        m = lambda i: sum(float(x[i]) for x in o) / len(o)
        print(f'mean rho ({group}, {len(o)} pairs): layer weights {m(3):.3f}   CCA-word {m(4):.3f}')
print('(paper: 0.66 vs 0.90 over 10 pairs incl. large models)')
