"""Values of the paper's Figs. 5, 6 and 7 (arXiv:2211.03929v3, page 4), read from the vector PDF.
Fig. 5: Spearman rho bars; CCA-word = solid blue rectangles, CCA-phone = hatched bars drawn as grey outlines; bars start
        below the axis (0.5) and are clipped, so the visible top edge is the value; a bar not visible = rho < 0.5.
Fig. 6: scatter points = red circles; layer numbers = the text labels, matched to points by optimal assignment.
Fig. 7: all-layers bars = light-purple rectangles; best-layer bars = pattern-filled clip rectangles; the best layer is
        the "T<n>" label above each pair.
Axes are calibrated from their tick marks (pdfplot.yaxis / xaxis below). Writes paper/fig5_values.csv,
fig6_values.csv, fig7_values.csv. Usage: PYTHONPATH=<dir with pymupdf> python paper/extract_bars_scatter.py"""
import csv
import os

import numpy as np
import pymupdf
from scipy.optimize import linear_sum_assignment

from pdfplot import HERE, PDF, numbers, rc, visible_drawings, yaxis

doc = pymupdf.open(PDF); page = doc[3]; nums = numbers(page)
words = page.get_text('words')


def clipped():
    """all drawings and clip rects with their visible (clipped) rectangle."""
    clips, out = {}, []
    for g in page.get_drawings(extended=True):
        lvl = g.get('level', 0)
        if g['type'] == 'group':
            clips = {l: r for l, r in clips.items() if l < lvl}
            continue
        eff = pymupdf.Rect(-1e9, -1e9, 1e9, 1e9)
        for l, r in clips.items():
            if l < lvl:
                eff &= r
        if g['type'] == 'clip':
            clips = {l: r for l, r in clips.items() if l < lvl}
            r = pymupdf.Rect(g['scissor']).normalize(); clips[lvl] = r
            v = r & eff
            if not v.is_empty:
                out.append(('clip', None, v, g))
            continue
        v = g['rect'] & eff
        if not v.is_empty and v.width > .2 and v.height > .2:
            out.append((g['type'], rc(g.get('fill')), v, g))
    return out


def xaxis(rect):
    """linear map pdf-x -> value from the x tick marks (black vertical 0.4-pt lines below the axes) and labels."""
    x0, y0, x1, y1 = rect
    ticks = sorted({round(g['items'][0][1].x, 3) for g, _ in visible_drawings(page)
                    if rc(g.get('color')) == (0.0, 0.0, 0.0) and len(g['items']) == 1 and g['items'][0][0] == 'l'
                    and abs(g['items'][0][1].x - g['items'][0][2].x) < .01 and abs(min(g['items'][0][1].y, g['items'][0][2].y) - y1) < .3
                    and x0 - .5 <= g['items'][0][1].x <= x1 + .5})
    labs = sorted([n for n in nums if x0 - 5 < n[1] < x1 + 5 and y1 < n[2] < y1 + 10], key=lambda n: n[1])
    if len(labs) != len(ticks):
        raise ValueError(f'x axis {rect}: {len(ticks)} ticks, {len(labs)} labels')
    a, b = np.polyfit(ticks, [n[0] for n in labs], 1)
    return (lambda x: a * x + b), max(abs(a * t + b - n[0]) for t, n in zip(ticks, labs))


els = clipped()
r2 = lambda r: tuple(round(v, 2) for v in r)

# ---------------- Fig. 5 ----------------
F5 = {(87.09, 76.87, 177.91, 137.64): 'wav2vec2-base', (193.56, 76.87, 284.39, 137.64): 'wav2vec2-large',
      (87.09, 159.25, 177.91, 220.02): 'HuBERT-base', (193.56, 159.25, 284.39, 220.02): 'HuBERT-large'}
TASKS5 = ['PR', 'ASR', 'SLURP', 'IC']
f5 = []
for rect, model in F5.items():
    f, resid, _ = yaxis(page, rect, nums)
    R = pymupdf.Rect(rect)
    word = sorted([v for t, fill, v, g in els if fill == (0.27, 0.51, 0.71) and t == 'fs' and R.contains(v.tl + (0, .5))
                   and v.width < 8], key=lambda v: v.x0)
    phone = sorted([v for t, fill, v, g in els if t == 's' and rc(g.get('color')) == (0.5, 0.5, 0.5) and g['items'][0][0] == 're'
                    and R.contains(v.tl + (0, .5)) and v.width < 8], key=lambda v: v.x0)
    # bar slots: 4 tasks x (phone, word); a missing bar = below 0.5
    slots = np.linspace(R.x0, R.x1, 9)
    for i, task in enumerate(TASKS5):
        get = lambda bars: next((f(v.y0) for v in bars if R.x0 + (R.x1 - R.x0) * i / 4 <= v.x0 < R.x0 + (R.x1 - R.x0) * (i + 1) / 4), None)
        p, w = get(phone), get(word)
        fmt = lambda x: '<0.5' if x is None or x < .5 + 1e-3 else f'{x:.3f}'
        f5.append((model, task, fmt(p), fmt(w)))
        print(f'Fig5 {model:15s} {task:5s} phone {fmt(p):>6s} word {fmt(w):>6s} (y fit resid {resid:.5f})')
csv.writer(open(os.path.join(HERE, 'fig5_values.csv'), 'w', newline='')).writerows(
    [('model', 'task', 'rho_cca_phone', 'rho_cca_word')] + f5)

# ---------------- Fig. 7 ----------------
F7 = {'ASR (100 - WER)': (348.9, 93.8, 425.9, 148.3), 'PR (100 - PER)': (459.6, 93.8, 536.6, 148.3)}
F7['SLURP scenario (ACC)'] = (348.9, 176.2, 425.9, 230.7)   # axes clip rectangles of the lower panels
F7['IC (ACC)'] = (459.6, 176.2, 536.6, 230.7)
MODELS7 = ['wav2vec2-base', 'HuBERT-base', 'wav2vec2-large', 'HuBERT-large']
f7 = []
for task, rect in F7.items():
    f, resid, labs = yaxis(page, rect, nums)
    R = pymupdf.Rect(rect)
    allb = sorted([v for t, fill, v, g in els if fill == (0.49, 0.35, 0.6) and t == 'fs' and abs(v.width - 5) < .2
                   and R.x0 <= v.x0 <= R.x1 and R.y0 - 1 <= v.y0 <= R.y1], key=lambda v: v.x0)
    best = sorted([v for t, fill, v, g in els if t == 'clip' and abs(v.width - 5) < .2 and R.x0 <= v.x0 <= R.x1
                   and R.y0 - 1 <= v.y0 <= R.y1], key=lambda v: v.x0)
    tl = sorted([(x0, w) for x0, y0, x1, y1, w, *_ in words if w.startswith('T') and w[1:].isdigit() and R.x0 <= x0 <= R.x1
                 and R.y0 - 12 <= y0 <= R.y1], key=lambda t: t[0])
    assert len(allb) == len(best) == len(tl) == 4, (task, len(allb), len(best), len(tl))
    for m, a, b, (_, lay) in zip(MODELS7, allb, best, tl):
        f7.append((task, m, lay, f'{f(a.y0):.2f}', f'{f(b.y0):.2f}'))
        print(f'Fig7 {task:22s} {m:15s} best {lay:4s} all-layers {f(a.y0):6.2f}  best layer {f(b.y0):6.2f}  (axis {labs[0]}..{labs[-1]}, resid {resid:.4f})')
csv.writer(open(os.path.join(HERE, 'fig7_values.csv'), 'w', newline='')).writerows(
    [('task', 'model', 'best_layer', 'all_layers_score', 'best_layer_score')] + f7)

# ---------------- Fig. 6 ----------------
# A point's x value is the layer's CCA score, extracted exactly from Figs. 3-4 (figs1-4_values.csv), so each point's
# layer = the layer whose Fig. 3/4 value is nearest; the printed layer labels (matched by optimal assignment) check it.
F6 = {(74.06, 286.81, 171.1, 354.59): ('HuBERT-large', 'SLURP-scenario acc', 'word', 'HuBERT', 'large'),
      (200.87, 286.81, 297.91, 354.59): ('HuBERT-base', 'IC acc', 'word', 'HuBERT', 'small'),
      (74.06, 378.5, 171.1, 446.28): ('wav2vec2-large', 'PR 100-PER', 'phone', 'W2V2', 'large'),
      (200.87, 378.5, 297.91, 446.28): ('wav2vec2-base', 'ASR 100-WER', 'phone', 'W2V2', 'small')}
cc = {}
for r in csv.DictReader(open(os.path.join(HERE, 'figs1-4_values.csv'))):
    cc.setdefault((r['analysis'], r['model'], r['panel']), {})[int(r['stage'][1:])] = float(r['value'])
f6 = []
for rect, (model, task, cca, pmodel, size) in F6.items():
    fy, ry, _ = yaxis(page, rect, nums); fx, rx = xaxis(rect)
    R = pymupdf.Rect(rect); curve = cc[(cca, pmodel, size)]
    pts = sorted({(round((v.x0 + v.x1) / 2, 2), round((v.y0 + v.y1) / 2, 2)) for t, fill, v, g in els
                  if fill == (1.0, 0.0, 0.0) and t == 'fs' and g['items'][0][0] == 'c'
                  and R.contains(pymupdf.Point((v.x0 + v.x1) / 2, (v.y0 + v.y1) / 2))})
    labs = [((x0 + x1) / 2, (y0 + y1) / 2, int(w)) for x0, y0, x1, y1, w, *_ in words
            if w.isdigit() and R.x0 <= x0 and x1 <= R.x1 and R.y0 <= y0 and y1 <= R.y1]
    cost = np.array([[np.hypot(px - lx, py - ly) for lx, ly, _ in labs] for px, py in pts])
    lab_of = {i: labs[j][2] for i, j in zip(*linear_sum_assignment(cost))}
    agree = 0
    for i, (px, py) in enumerate(pts):
        xv = fx(px); lay = min(curve, key=lambda l: abs(curve[l] - xv)); err = abs(curve[lay] - xv)
        agree += lab_of.get(i) == lay
        f6.append((model, task, f'CCA-{cca}', lay, f'{xv:.3f}', f'{fy(py):.2f}', f'{err:.4f}', lab_of.get(i, '')))
    rows = sorted([r for r in f6 if r[0] == model], key=lambda r: r[3])
    print(f'Fig6 {model:15s} {task:20s} {len(pts)} points; layer from CCA x-value, max |x - Fig.3/4| '
          f'{max(float(r[6]) for r in rows):.4f}; printed labels agree {agree}/{len(lab_of)}: ' +
          ' '.join(f'L{r[3]}={r[5]}' for r in rows))
csv.writer(open(os.path.join(HERE, 'fig6_values.csv'), 'w', newline='')).writerows(
    [('model', 'task', 'cca', 'layer', 'cca_value', 'task_score', 'x_match_error', 'printed_label')] + f6)
print('written fig5_values.csv fig6_values.csv fig7_values.csv')
