"""Build the final-evaluation deck (10 slides) as an editable .pptx, mirroring the claude.ai Slides deck
https://claude.ai/artifact/R1xYHHViZPy2Ns5Pc1xcJQ. Usage: python docs/make_final_pptx.py OUT.pptx DB_SAMPLE_PNG
(needs python-pptx)."""
import os
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, DB_SAMPLE = sys.argv[1], sys.argv[2]
IMG_OVERLAY = os.path.join(W, 'paper', 'paper_vs_ours.png')
IMG_NOISEFT = os.path.join(W, 'downstream', 'summary', 'noise_ft', 'best_layer.png')

C = lambda h: RGBColor.from_string(h)
INK, SOFT, MUTED, ACC, WARM = C('1B2A3A'), C('44525F'), C('56636F'), C('2F6690'), C('A6501A')
BG, BG2, CARD, LINE, HI, KEY = C('F7F6F2'), C('ECF0F3'), C('FCFBF8'), C('CDD5DD'), C('E3EDF5'), C('2F6690')
FONT = 'Arial'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
L, R = 0.75, 12.583          # left / right margin (in)
CW = R - L                   # content width


def slide(bg):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = bg
    return s


def text(s, x, y, w, h, runs, size=14, color=SOFT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.15):
    """runs: str, or list of paragraphs; each paragraph a str or a list of (text, {bold, color}) pieces."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.line_spacing = spacing
        for piece, opt in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run(); r.text = piece
            r.font.name = FONT; r.font.size = Pt(opt.get('size', size))
            r.font.bold = opt.get('bold', bold); r.font.color.rgb = opt.get('color', color)
    return tb


def bullets(s, x, y, w, h, items, size=14, color=SOFT):
    tb = text(s, x, y, w, h, [[('•  ', {}), *([(it, {})] if isinstance(it, str) else it)] for it in items], size, color)
    for p in tb.text_frame.paragraphs:
        p.space_after = Pt(6)
    return tb


def header(s, eyebrow, title, dark=False):
    text(s, L, 0.55, CW, 0.3, eyebrow, 12, C('9CC3E0') if dark else ACC, bold=True)
    text(s, L, 0.85, CW, 0.7, title, 25, C('F2F0EA') if dark else INK, bold=True)


def footer(s, src):
    text(s, L, 6.95, CW, 0.3, src, 10, MUTED)


def box(s, x, y, w, h, fill=CARD, line=LINE, dash=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = fill
    b.line.color.rgb = line; b.line.width = Pt(1.5)
    if dash:
        b.line.dash_style = 4  # dash
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 0.08
    b.shadow.inherit = False
    b.text_frame.text = ''
    return b


def card(s, x, y, w, h, title, body=None, fill=CARD, line=LINE, dash=False, tsize=15, bsize=12, center=False):
    box(s, x, y, w, h, fill, line, dash)
    paras = [[(title, {'bold': True, 'color': INK, 'size': tsize})]]
    if body:
        paras.append([(body, {'size': bsize})])
    text(s, x + 0.15, y + 0.1, w - 0.3, h - 0.2, paras, bsize,
         anchor=MSO_ANCHOR.MIDDLE if center else MSO_ANCHOR.TOP)


def arrow(s, x1, y1, x2, y2, color=MUTED, dash=False):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(2)
    if dash:
        c.line.dash_style = 4
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn('a:tailEnd')); tail.set('type', 'triangle'); tail.set('w', 'med'); tail.set('len', 'med')
    return c


def table(s, x, y, w, rows, colw, size=12, hi_rows=(), head_colors=None, row_h=0.36):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(w * cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = t.cell(i, j); cell.text = ''
            cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = INK if i == 0 else (HI if i in hi_rows else (CARD if i % 2 else C('F3F4F2')))
            p = cell.text_frame.paragraphs[0]
            bold = i == 0 or (isinstance(val, tuple) and val[1])
            r = p.add_run(); r.text = val[0] if isinstance(val, tuple) else val
            r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold
            col = C('F2F0EA') if i == 0 else INK
            if i == 0 and head_colors and head_colors.get(j):
                col = head_colors[j]
            r.font.color.rgb = col
    return t


def notes(s, txt):
    s.notes_slide.notes_text_frame.text = txt


# 1 ─ cover
s = slide(INK)
text(s, L, 1.3, CW, 0.3, 'FINAL EVALUATION · 4 DECEMBER 2026', 13, C('9CC3E0'), bold=True)
text(s, L, 1.75, CW, 2.2, 'Comparative Layer-Wise Representational Stability of Wav2Vec 2.0 and HuBERT '
     'Under Simulated Acoustic Degradation', 36, C('F2F0EA'), bold=True, spacing=1.05)
text(s, L, 4.15, CW, 0.8, 'Reproducing Pasad, Shi & Livescu (ICASSP 2023) with CCA / PWCCA on wav2vec 2.0 and HuBERT, '
     'base and large, and extending it to noisy speech', 16, C('C9D6E0'))
text(s, L, 5.2, CW, 0.8, [[('Repaka Doshik Rahul', {'bold': True}), ('  |  2026701035', {})],
                          [('Iska Puneeth Abhishek', {'bold': True}), ('  |  2026701051', {})]], 16, C('F2F0EA'))
notes(s, 'Same project as the mid-project review on 3 November. This talk concentrates on what was done after it: '
         'the downstream tasks for all models, and the whole noise part of the title.')

# 2 ─ problem definition
s = slide(BG2)
header(s, 'PROBLEM DEFINITION AND OBJECTIVES', 'What each layer encodes, and how stable it is under noise')
text(s, L, 1.55, CW, 0.75, [[('Problem: ', {'bold': True, 'color': INK}),
     ('wav2vec 2.0 and HuBERT are used layer by layer, but what each layer encodes is not obvious. PWCCA measures how '
      'similar each layer is to acoustic features, phones and words; this tells us which layer to use without training '
      'a probe per layer.', {})]], 15)
table(s, L, 2.45, CW, [
    ['#', 'Objective', 'Status'],
    ['1', 'Implement the four CCA analyses (intra, mel, phone, word) from scratch', 'Done at mid-review'],
    ['2', 'Reproduce the findings for wav2vec2-base, HuBERT-base and rand-init', 'Done at mid-review'],
    ['3', 'Extend to wav2vec2-large and HuBERT-large', 'CCA at mid-review; downstream since'],
    ['4', 'Test whether CCA predicts downstream performance (PR, ASR, SLURP)', ('Done since mid-review, all 4 models', True)],
    ['5', 'Layer-wise stability under simulated degradation (white noise)', ('Done since mid-review', True)],
    ['6', 'New: can training under noise recover the lost performance?', ('Done since mid-review', True)],
], [0.05, 0.62, 0.33], 13, hi_rows=(4, 5, 6), row_h=0.5)
footer(s, 'Highlighted: work after the mid-project review (3 Nov)')
notes(s, 'Objectives 1–4 are the mid-review list. Objective 5 is the “simulated acoustic degradation” in our title, '
         'planned at the mid-review for 3–24 Nov. Objective 6 was added after seeing the noise results.')

# 3 ─ methodology
s = slide(BG)
header(s, 'OVERALL METHODOLOGY', 'The mid-review pipeline, plus two noise stages')
steps = [('1 · DATA', 'LibriSpeech, SLURP, forced alignments'), ('2 · MODEL', 'frozen wav2vec 2.0 / HuBERT, base and large'),
         ('3 · FEATURES', 'every layer; phone and word segments'), ('4 · PWCCA + PROBES', 'CCA per layer; one task probe per layer')]
bw, gap = 2.55, (CW - 4 * 2.55) / 3
for i, (t_, b_) in enumerate(steps):
    x = L + i * (bw + gap)
    box(s, x, 1.65, bw, 1.0)
    text(s, x + 0.15, 1.73, bw - 0.3, 0.85, [[(t_, {'bold': True, 'color': ACC, 'size': 12})], [(b_, {'size': 13})]], 13)
    if i < 3:
        arrow(s, x + bw + 0.08, 2.15, x + bw + gap - 0.08, 2.15)
card(s, L, 2.95, CW, 0.55, 'New · white noise at 20, 10, 5, 0 dB, at test time and in training',
     line=WARM, dash=True, tsize=15, center=True)
card(s, L, 4.25, 2.45, 1.3, 'Setup', 'Base models, PR, probe on layer 4, 6, 8, 10 or 12')
conds = ['1 · Frozen model, clean-trained probe', '2 · Frozen model, noise-trained probe', '3 · Lower layers fine-tuned under noise']
for i, c_ in enumerate(conds):
    card(s, 4.05, 3.85 + i * 0.75, 4.5, 0.6, c_, tsize=14, center=True)
    arrow(s, L + 2.45, 4.9, 4.05, 4.15 + i * 0.75)
    arrow(s, 8.55, 4.15 + i * 0.75, 9.9, 4.9)
card(s, 9.9, 4.25, R - 9.9, 1.3, 'Test', 'clean, 20, 10, 5, 0 dB; same noise in every run', fill=HI, line=KEY)
arrow(s, 6.3, 3.5, 6.3, 3.85, WARM, dash=True)
footer(s, 'Controls: condition 3 on clean audio only, and with a second seed · docs/13_noise_finetuning.md')
notes(s, 'Top row: the pipeline shown at the mid-review. New since then: noise added to the audio, and the '
         'training-under-noise experiment. Condition 2 vs 1 shows what the probe alone recovers; 3 vs 2 shows what '
         'adapting the layers adds. Fine-tuning: transformer layers below the probe, learning rate 5e-5, CNN frozen, '
         '5,000 steps at batch 4 × 8.')

# 4 ─ experiments description
s = slide(BG2)
header(s, 'EXPERIMENTS DESCRIPTION', 'Database and experiments')
text(s, L, 1.6, 6.2, 1.6, [[('Database: ', {'bold': True, 'color': INK}),
     ('LibriSpeech dev-clean, 2,703 utterances, 40 speakers, 5.4 h (CCA); train-clean-100 / test-clean, 28,539 / 2,620 '
      'utterances (PR, ASR); SLURP, 119,881 / 13,078 recordings (intent). ', {}),
     ('New: ', {'bold': True, 'color': INK}), ('noisy copies at 20 / 10 / 5 / 0 dB.', {})]], 14)
table(s, L, 3.3, 6.2, [
    ['Experiment', 'Metric'],
    ['CCA intra, mel, phone, word', 'PWCCA'],
    ['Probes for all 4 models: PR, ASR, SLURP', 'PER, WER, accuracy'],
    ['CCA vs downstream, all tasks', 'Spearman ρ'],
    ['CCA and probes under white noise', 'PWCCA, PER, WER, acc.'],
    ['Training under noise, 3 conditions', 'PER'],
], [0.6, 0.4], 13, hi_rows=(2, 3, 4, 5), row_h=0.45)
s.shapes.add_picture(DB_SAMPLE, Inches(7.3), Inches(1.6), width=Inches(5.28))
text(s, 7.3, 4.65, 5.28, 0.7, 'Utterance 1272-128104-0014, “by harry quilter m a” (2.2 s): waveform, log-mel and the word '
     'and phone boundaries used to pool segments.', 12, MUTED)
footer(s, 'Highlighted: experiments run after the mid-project review')
notes(s, 'Noise fine-tuning data: train-clean-100 with each utterance clean or at 20, 10, 5 or 0 dB at random; model '
         'selection on clean dev-clean; test on test-clean at all five levels with a fixed noise seed.')

# 5 ─ work done
s = slide(BG)
header(s, 'WORK DONE SINCE THE MID-PROJECT REVIEW', 'Every planned item is finished')
ok = lambda: ('Done', True)
table(s, L, 1.6, CW, [
    ['No', 'Work item (continuing the mid-review list 1–9)', 'Dates', 'Status'],
    ['8', 'Downstream ASR, SLURP-scenario, SLURP-action, base models (84 runs)', 'to 10 Nov', ok()],
    ['9', 'Documentation: step docs, final report, environments, checksums', 'to 3 Dec', ok()],
    ['10', 'Spearman ρ, CCA vs task, all tasks and models', 'Nov', ok()],
    ['11', 'Downstream, large models (92 runs) + layer-24 normalisation fix', '10–26 Nov', ok()],
    ['12', 'CCA under white noise, 4 models × 4 SNRs', '8–12 Nov', ok()],
    ['13', 'Clean-trained probes tested under noise', '19–26 Nov', ok()],
    ['14', 'Training under noise (30 runs) + controls (6 runs)', '28 Nov–2 Dec', ok()],
    ['15', 'Audit of all 151 run logs for skipped batches; 3 reruns', '30 Nov', ok()],
    ['16', 'Paper’s values extracted from its PDF (1,099 values)', '2–3 Dec', ok()],
], [0.05, 0.65, 0.15, 0.15], 13, row_h=0.42)
text(s, L, 6.0, CW, 0.5, 'Not done: intent classification on Fluent Speech Commands (licence); 7 of the paper’s 11 models; '
     'full-length probe training.', 14)
footer(s, 'docs/10_final_report.md §11')
notes(s, 'Items 8 and 9 were “running” and “planned” at the mid-review. Quality checks: the audit (item 15) found three '
         'runs that had silently skipped batches on GPU out-of-memory; they were rerun alone and no layer ranking changed. '
         'Item 16 gives exact paper numbers instead of by-eye readings.')

# 6 ─ downstream results
s = slide(BG)
header(s, 'RESULTS · DOWNSTREAM, ALL FOUR MODELS (NEW SINCE MID-REVIEW)', 'Best layer and score: the paper and ours')
table(s, L, 1.6, CW, [
    ['Task', 'Source', 'wav2vec2-base', 'HuBERT-base', 'wav2vec2-large', 'HuBERT-large'],
    ['ASR WER % ↓', 'Paper', 'L9: 5.86', 'L10: 5.88', 'L15: 3.94', 'L21: 3.48'],
    ['', ('Ours', True), 'L9: 7.10', 'L10: 7.06', 'L15: 4.66', 'L21: 4.13'],
    ['PR PER % ↓', 'Paper', 'L8: 6.82', 'L10: 5.84', 'L15: 4.83', 'L22: 3.37'],
    ['', ('Ours', True), 'L9: 7.52', 'L10: 6.70', 'L16: 8.65', 'L24: 4.87'],
    ['SLURP acc % ↑', 'Paper', 'L8: 47.38', 'L9: 62.51', 'L12: 65.63', 'L20: 68.82'],
    ['', ('Ours', True), 'L7: 34.72', 'L9: 57.76', 'L12: 63.82', 'L20: 66.69'],
], [0.17, 0.11, 0.18, 0.18, 0.18, 0.18], 13, hi_rows=(2, 4, 6), row_h=0.38)
table(s, L, 4.6, CW, [
    ['Spearman ρ, CCA-word vs task', 'wav2vec2-base', 'HuBERT-base', 'wav2vec2-large', 'HuBERT-large'],
    ['PR (paper / ours)', '0.90 / 0.93', '0.90 / 0.93', '0.68 / 0.63', '0.95 / 0.86'],
    ['ASR (paper / ours)', '0.66 / 0.83', '0.90 / 0.90', '0.71 / 0.71', '0.95 / 0.91'],
    ['SLURP (paper / ours)', '0.98 / 0.88', '1.00 / 1.00', '0.90 / 0.96', '0.96 / 0.93'],
], [0.28, 0.18, 0.18, 0.18, 0.18], 13, row_h=0.38)
footer(s, 'paper/compare_fig7.csv, compare_fig5.csv · paper values extracted from its PDF')
notes(s, 'Best layer identical in 8 of 12 cases and one layer apart in 3; for HuBERT-large PR the paper’s L22 was not among '
         'the 8 layers we probed. Our error rates are higher because probes were trained for fewer steps (PR 5k, ASR and '
         'SLURP 15k). wav2vec2-base SLURP with 50k steps reaches 41.5 % at L8, the paper’s best layer. New finding: '
         'wav2vec2-large layer 24 probed directly gives ASR WER 98.4 % (all layers 99.6 %); with normalised features all '
         'layers give 4.50 %.')

# 7 ─ ours vs the authors
s = slide(BG2)
header(s, 'RESULTS · OURS VS THE AUTHORS (CCA)', 'CCA at the paper’s peak layer: paper, authors’ code, ours')
s.shapes.add_picture(IMG_OVERLAY, Inches(L), Inches(1.6), width=Inches(6.6))
ly = 1.6 + 6.6 * 840 / 1920 + 0.2
for i, (kind, lab) in enumerate([('paper', 'Paper (from its PDF)'), ('code', 'Authors’ code'), ('ours', 'Ours')]):
    x = L + i * 2.2
    if kind == 'paper':
        b = box(s, x, ly + 0.05, 0.45, 0.1, C('B8B8B8'), C('B8B8B8'))
    else:
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(ly + 0.1), Inches(x + 0.45), Inches(ly + 0.1))
        c.line.width = Pt(3); c.line.color.rgb = C('D9601A') if kind == 'code' else C('1F5FA0')
        if kind == 'code':
            c.line.dash_style = 4
    text(s, x + 0.55, ly - 0.02, 1.6, 0.3, lab, 13, INK, bold=kind == 'ours')
table(s, 7.65, 1.6, R - 7.65, [
    ['Model', 'CCA', 'Paper', 'Code', 'Ours'],
    ['wav2vec2-base', 'phone', '0.803', '0.800', '0.832'],
    ['HuBERT-base', 'phone', '0.842', '0.836', '0.875'],
    ['wav2vec2-large', 'phone', '0.759', '0.760', '0.799'],
    ['HuBERT-large', 'phone', '0.837', '0.836', '0.875'],
    ['wav2vec2-base', 'word', '0.663', '0.649', '0.646'],
    ['HuBERT-base', 'word', '0.667', '0.664', '0.663'],
    ['wav2vec2-large', 'word', '0.581', '0.575', '0.575'],
    ['HuBERT-large', 'word', '0.697', '0.696', '0.693'],
], [0.36, 0.16, 0.16, 0.16, 0.16], 12, row_h=0.36,
    head_colors={2: C('D0D0D0'), 3: C('F0A070'), 4: C('9CC3E0')})
text(s, L, 5.45, CW, 0.8, 'Mel peak: paper 0.75–0.79, authors’ code 0.71–0.77, ours 0.65–0.71. Peak layer the same in 14 of '
     '16 curves. New since mid-review: the paper’s values are read exactly from its PDF, not by eye.', 14)
footer(s, 'paper/compare_cca_layers.csv · paper/paper_vs_ours.png')
notes(s, 'The authors’ code gives the paper’s values, so the paper’s figures come from that code. Ours is higher for phone '
         '(regularisation scaling) and lower for mel (frame folds split by utterance). The two curves with a different '
         'peak are near-ties in the paper itself: HuBERT-large mel T2 0.786 vs T1 0.783; wav2vec2-large word L12 0.581 vs '
         'L10 0.580.')

# 8 ─ noise
s = slide(BG)
header(s, 'RESULTS · STABILITY UNDER WHITE NOISE (NEW SINCE MID-REVIEW)', 'Word information is lost first; HuBERT holds up better')
cols = [0.36, 0.128, 0.128, 0.128, 0.128, 0.128]
table(s, L, 1.6, CW, [
    ['Peak CCA-word (layer)', 'clean', '20 dB', '10 dB', '5 dB', '0 dB'],
    ['wav2vec2-base (L7)', '0.646', '0.617', '0.472', '0.297', '0.122'],
    ['HuBERT-base (L9)', '0.663', '0.649', '0.580', '0.457', '0.251'],
    ['wav2vec2-large (L10)', '0.578', '0.556', '0.419', '0.256', '0.125'],
    ['HuBERT-large (L21)', '0.693', '0.686', '0.639', '0.500', '0.217'],
], cols, 13, row_h=0.36)
table(s, L, 3.65, CW, [
    ['Clean-trained probe, best layer', 'clean', '20 dB', '10 dB', '5 dB', '0 dB'],
    ['HuBERT-large, ASR WER %', '4.1', '4.6', '11.4', '38.8', '83.7'],
    ['wav2vec2-large, ASR WER %', '4.7', '7.7', '40.9', '74.0', '95.2'],
    ['HuBERT-large, PR PER %', '4.9', '5.9', '17.7', '45.5', '75.4'],
    ['wav2vec2-large, PR PER %', '8.7', '12.9', '41.4', '70.0', '83.0'],
], cols, 13, row_h=0.36)
text(s, L, 5.65, CW, 0.4, 'Peak CCA-mel stays high: 0.65–0.72 clean, 0.52–0.56 at 0 dB.', 14)
footer(s, 'downstream/summary/noise/cca_peaks.csv, best_layer_shift.csv · docs/11_noise.md')
notes(s, 'HuBERT-large keeps L21 as its best ASR layer at every noise level; wav2vec2-large’s best PR layer moves down from '
         'L16 to L10 at 5 dB and L8 at 0 dB. Deeper layers are more robust than shallow ones, and clean CCA still picks '
         'good layers down to 5 dB.')

# 9 ─ training under noise
s = slide(BG2)
header(s, 'RESULTS · TRAINING UNDER NOISE (NEW SINCE MID-REVIEW)', 'Fine-tuning under noise recovers almost everything')
table(s, L, 1.6, CW, [
    ['PR PER %, base models', 'w2v2 clean', 'w2v2 10 dB', 'w2v2 0 dB', 'HuBERT clean', 'HuBERT 10 dB', 'HuBERT 0 dB'],
    ['Frozen, clean-trained probe', '7.9', '28.4', '81.3', '6.7', '17.6', '63.6'],
    ['Frozen, noise-trained probe', '10.0', '22.8', '69.9', '8.1', '15.6', '54.6'],
    ['Control: fine-tuned on clean audio', '2.3', '15.9', '75.1', '2.3', '9.0', '58.9'],
    ['Fine-tuned under noise', ('2.3', True), ('3.8', True), ('12.8', True), ('2.3', True), ('3.5', True), ('11.6', True)],
], [0.34, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11], 13, hi_rows=(4,), row_h=0.36)
pw = 6.4
s.shapes.add_picture(IMG_NOISEFT, Inches(L + (CW - pw) / 2), Inches(3.65), width=Inches(pw))
footer(s, 'downstream/summary/noise_ft/best_layer.csv, controls.csv')
notes(s, 'Frozen rows show the best of layers 4–12 at each noise level; fine-tuned rows are layer 12. A second seed of the '
         'last row gives 12.6 and 11.7 at 0 dB. The clean-only control reaches the same clean score but stays near the '
         'frozen model at 0 dB, so the gain comes from training under noise.')

# 10 ─ analysis and summary
s = slide(BG)
header(s, 'ANALYSIS, SUMMARY AND FURTHER SCOPE', 'The paper’s claims, now complete, plus the noise results')
table(s, L, 1.6, CW, [
    ['Claim', 'Base', 'Large', 'At mid-review'],
    ['Pre-training, not architecture, creates the trends', 'yes', 'n/a', 'yes'],
    ['wav2vec2 is autoencoder-like; HuBERT keeps content at the top', 'yes', 'yes, stronger', 'yes'],
    ['CCA tracks downstream performance (PR, ASR, SLURP)', 'yes, ρ 0.83–1.00', 'yes, ρ 0.63–0.96', 'base PR only'],
    ['Noise removes word information first; HuBERT more robust', 'yes', 'yes', 'not run'],
    ['Training under noise recovers performance', 'yes', 'not run', 'not run'],
], [0.52, 0.16, 0.16, 0.16], 13, hi_rows=(3, 4, 5), row_h=0.42)
half = (CW - 0.3) / 2
card(s, L, 4.5, half, 1.6, 'Summary', 'Phone error at 0 dB falls from 63.6–81.3 % (frozen) to 11.6–12.8 % after '
     'fine-tuning under noise.', fill=HI, line=KEY, tsize=16, bsize=14)
card(s, L + half + 0.3, 4.5, half, 1.6, 'Further scope', 'Full-length training · more models (WavLM, XLSR-53) · realistic '
     'noise (babble, reverberation) · noise fine-tuning for ASR and large models', tsize=16, bsize=14)
footer(s, 'Full report: sal_project_experiments/docs/10_final_report.md')
notes(s, 'ρ ranges are CCA-word vs task score over layers, ours. Not done: intent classification on Fluent Speech Commands '
         '(licence) and 7 of the paper’s 11 models.')

prs.save(OUT)
print('saved', OUT, len(prs.slides), 'slides')
