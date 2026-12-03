"""Values of the paper's line figures (Figs. 1-4: CCA-intra, -mel, -phone, -word), read from the vector PDF.
Each panel is an axes clip rectangle (pdfplot.py); its y axis comes from the tick marks and labels; each curve is the
1-pt polyline of one legend colour, its vertices in x order = layers (Fig. 1: L1..; Fig. 2: C1-C7, T1..; Figs. 3-4: L0..).
Writes paper/figs1-4_values.csv. Usage: PYTHONPATH=<dir with pymupdf> python paper/extract_lines.py"""
import csv
import os

import pymupdf

from pdfplot import HERE, PDF, axes_of, numbers, rc, yaxis

COL = {(0.0, 0.0, 0.0): 'WavLM', (0.0, 0.5, 0.0): 'HuBERT', (0.86, 0.46, 0.2): 'W2V2', (0.12, 0.56, 1.0): 'XLSR-53',
       (0.44, 0.49, 0.49): 'FaST-VGS', (0.46, 0.84, 0.77): 'FaST-VGS+', (1.0, 0.0, 0.0): 'AV-HuBERT',
       (0.49, 0.24, 0.6): 'rand-init'}
# page -> analyses of its panels sorted by (column, top)
LAYOUT = {1: ['intra', 'intra'], 2: ['mel', 'mel', 'phone', 'phone', 'word', 'word']}


def stages(exp, n):
    if exp == 'mel':
        return [f'C{i}' for i in range(1, 8)] + [f'T{i}' for i in range(1, n - 6)]
    return [f'L{i}' for i in (range(1, n + 1) if exp == 'intra' else range(n))]


doc = pymupdf.open(PDF); rows = []
for pi, exps in LAYOUT.items():
    page = doc[pi]; nums = numbers(page)
    panels = {k: v for k, v in axes_of(page).items()
              if any(rc(g.get('color')) in COL and abs((g.get('width') or 0) - 1) < .05 and len(g['items']) >= 3 for g in v)}
    for rect, exp in zip(sorted(panels, key=lambda r: (r[0] > 300, r[1])), exps):
        f, resid, labs = yaxis(page, rect, nums)
        size = 'small' if rect[2] - rect[0] < 150 else 'large'
        for g in panels[rect]:
            c = rc(g.get('color'))
            if c not in COL or g['type'] != 's' or abs((g.get('width') or 0) - 1) > .05 or len(g['items']) < 3:
                continue
            pts = [g['items'][0][1]] + [it[2] for it in g['items'] if it[0] == 'l']
            pts = sorted({(round(p.x, 2), round(p.y, 2)) for p in pts})
            st = stages(exp, len(pts)); vals = [f(y) for _, y in pts]
            print(f'{exp:5s} {size:5s} {COL[c]:10s} n={len(pts):2d} y-axis {labs[0]}..{labs[-1]} fit resid {resid:.5f}: ' +
                  ' '.join(f'{s}={v:.3f}' for s, v in zip(st, vals)))
            rows += [(exp, size, COL[c], s, f'{v:.4f}') for s, v in zip(st, vals)]
out = os.path.join(HERE, 'figs1-4_values.csv')
csv.writer(open(out, 'w', newline='')).writerows([('analysis', 'panel', 'model', 'stage', 'value')] + rows)
print('written', out, len(rows), 'values')
