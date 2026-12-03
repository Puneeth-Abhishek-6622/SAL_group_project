"""Read visible vector plot elements from the paper PDF (arXiv:2211.03929v3), honouring clipping.
The PDF embeds each figure file twice per panel (a visible copy and a hidden copy outside the figure's clip), so every
drawing is kept only if it lies inside the intersection of the clip rectangles active when it is drawn. Panels = the
axes clip rectangles (the innermost clip of width > 40 pt that contains plotted curves)."""
import os
import re
from collections import defaultdict

import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, '2211.03929v3.pdf')
rc = lambda c: tuple(round(v, 2) for v in c) if c else None


def visible_drawings(page):
    """[(drawing, axes_rect)] for drawings that are visible; axes_rect = innermost clip wider than 40 pt (or None)."""
    clips, out = {}, []
    for g in page.get_drawings(extended=True):
        lvl = g.get('level', 0)
        if g['type'] == 'clip':
            clips = {l: r for l, r in clips.items() if l < lvl}
            clips[lvl] = pymupdf.Rect(g['scissor']).normalize()
            continue
        if g['type'] == 'group':          # a new group ends the clips of the previous one at this depth
            clips = {l: r for l, r in clips.items() if l < lvl}
            continue
        act = [r for l, r in sorted(clips.items()) if l < lvl]
        eff = pymupdf.Rect(-1e9, -1e9, 1e9, 1e9)
        for r in act:
            eff &= r
        r = g['rect']
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if eff.is_empty or not (eff.x0 - .5 <= cx <= eff.x1 + .5 and eff.y0 - .5 <= cy <= eff.y1 + .5):
            continue
        axes = next((r for r in reversed(act) if r.width > 40 and r.height > 30), None)
        out.append((g, axes))
    return out


def numbers(page, pattern=r'-?\d+(\.\d+)?'):
    return [(float(w), (x0 + x1) / 2, (y0 + y1) / 2, w) for x0, y0, x1, y1, w, *_ in page.get_text('words')
            if re.fullmatch(pattern, w)]


def axes_of(page):
    """panel rect -> list of visible drawings drawn inside that axes clip."""
    res = defaultdict(list)
    for g, ax in visible_drawings(page):
        if ax is not None:
            res[(round(ax.x0, 2), round(ax.y0, 2), round(ax.x1, 2), round(ax.y1, 2))].append(g)
    return res


def yaxis(page, rect, nums=None):
    """linear map pdf-y -> value from the y tick marks (black 0.4-pt lines left of the axes) and their labels."""
    nums = nums if nums is not None else numbers(page)
    x0, y0, x1, y1 = rect
    ticks = []
    for g, _ in visible_drawings(page):
        if rc(g.get('color')) == (0.0, 0.0, 0.0) and len(g['items']) == 1 and g['items'][0][0] == 'l':
            a, b = g['items'][0][1], g['items'][0][2]
            if abs(a.y - b.y) < .01 and abs(max(a.x, b.x) - x0) < .3 and abs(a.x - b.x) < 3 and y0 - .5 <= a.y <= y1 + .5:
                ticks.append(round(a.y, 3))
    ticks = sorted(set(ticks), reverse=True)              # bottom to top
    labs = sorted([n for n in nums if x0 - 25 < n[1] < x0 and y0 - 5 < n[2] < y1 + 5], key=lambda n: -n[2])
    if len(labs) != len(ticks) or len(ticks) < 2:
        raise ValueError(f'axis {rect}: {len(ticks)} ticks, {len(labs)} labels')
    import numpy as np
    a, b = np.polyfit(ticks, [n[0] for n in labs], 1)
    resid = max(abs(a * t + b - n[0]) for t, n in zip(ticks, labs))
    return (lambda y: a * y + b), resid, [n[3] for n in labs]
