"""Framework figures (Figs 1, 2, 9, graphical abstract) in draw.io style; PNG/PDF at 600 dpi + editable .drawio."""
import sys, json, os
sys.stdout.reconfigure(encoding='utf-8'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import pubstyle
from pubstyle import BLK, TINT, INK, AGREE, AGREE_TINT
from drawio_engine import Diagram
ANA, OUT, DRAWIO = arg(1, OUTPUTS), arg(2, FIGURES), arg(3, os.path.join(FIGURES, 'drawio'))
os.makedirs(OUT, exist_ok=True)
os.makedirs(DRAWIO, exist_ok=True)
R = json.load(open(os.path.join(ANA, 'results.json'), encoding='utf-8')); SN = json.load(open(os.path.join(ANA, 'sens.json'), encoding='utf-8'))
M4 = {r['var']: r for r in R['M4']}
GREY, GREY_T, SOFT = '#6B6B6B', '#F3F4F6', '#4D4D4D'
def save(d, name):
    d.render(os.path.join(OUT, name)); d.drawio(os.path.join(DRAWIO, name + '.drawio')); print('saved', name)

# ================= Figure 1: analytical framework =================
d = Diagram(1240, 760, 'Figure 1 – Analytical framework')
d.text(290, 26, 'Explanatory blocks', fs=15, bold=True); d.text(735, 26, 'Sequential models', fs=15, bold=True); d.text(1065, 26, 'Outcome', fs=15, bold=True)
lanes = [('household', 'Household characteristics (controls)', ['Head’s education', 'Head’s income band'], 52, 112, None),
         ('dwelling', 'Dwelling conditions', ['Persons per bedroom', 'Reported housing problems', 'Perceived overcrowding in the house*'], 184, 138, 'H1'),
         ('rental', 'Rental arrangements and insecurity', ['Monthly rent and rent dissatisfaction', 'Rental agreement type', 'Perceived eviction risk'], 342, 138, 'H2, H3'),
         ('neigh', 'Neighbourhood conditions', ['Service problems (road near house, drainage, waste)', 'Distance to services', 'Monsoon unlivability', 'Relative economic disadvantage'], 500, 160, 'H4')]
mods = ['M1 · household', 'M2 · + dwelling', 'M3 · + rental and insecurity', 'M4 · + neighbourhood']
cys = []
for (b, title, items, y, h, hyp), md in zip(lanes, mods):
    d.lane('L' + b, 20, y, 540, h, title, BLK[b], TINT[b], fs=14, hh=34)
    d.node('I' + b, 34, y + 44, 512, h - 56, '\n'.join('•  ' + it for it in items), fill='#FFFFFF', stroke='#D9D9D9', sw=1,
           fs=13, align='left', valign='middle', spacing=12, rounded=6)
    cy = y + h / 2 + 17; cys.append(cy)
    d.node('M' + b, 640, cy - 30, 190, 60, md.replace(' · ', '\n'), fill=GREY_T, stroke='#A6A6A6', sw=1.3, fs=13, rounded=10)
    d.edge([(560, cy), (640, cy)], color=BLK[b], sw=2, label=hyp, lfs=11, lpos=(600, cy - 18) if hyp else None)
for a, b in zip(cys[:-1], cys[1:]):
    d.edge([(735, a + 30), (735, b - 30)], color='#9A9A9A', sw=1.4)
d.node('OUT', 915, 250, 300, 250, '', fill=AGREE_TINT, stroke=AGREE, sw=2, rounded=14)
d.text(1065, 318, 'Intention to move', fs=19, bold=True)
d.text(1065, 372, '‘Often feel like leaving\nthis house’', fs=14, color='#444444', italic=True)
d.text(1065, 438, 'disagree  ·  neutral  ·  agree', fs=13, color='#444444')
d.edge([(830, cys[3]), (872, cys[3]), (872, 440), (915, 440)], color=INK, sw=2.2, label='H5', lfs=11, lpos=(872, 520))
d.node('NOTE', 20, 682, 1195, 62, 'Respondents are nested in 31 wards; inference uses a wild cluster score bootstrap, a ward jackknife and a random-intercept check.\n'
       'Arrows show hypothesised associations tested with cross-sectional data, not causal paths.  *Pre-specified in the neighbourhood block (Section 2.3).',
       fill='#F7F7F7', stroke='#CFCFCF', sw=1, fs=12.5, color='#3A3A3A', rounded=8)
save(d, 'Figure_1')

# ================= Figure 2: methodological framework =================
d = Diagram(1300, 600, 'Figure 2 – Methodological framework')
stages = [('1  Research design', ['Khulna City\nCorporation', 'Cross-sectional\ntenant survey', 'ArcGIS Survey123,\nface to face'], '#0072B2', '#E5F1F8'),
          ('2  Sampling', ['713 tenant\nhouseholds', 'All 31 wards', 'Spatially dispersed;\nno documented frame'], '#56B4E9', '#E8F5FC'),
          ('3  Data preparation', ['Screening\nand audit', 'Structural vs\nmissing values', 'Composite scores', 'Analytic sample\nn = 663'], '#E69F00', '#FCF1DC'),
          ('4  Variable blocks', ['Household', 'Dwelling', 'Rental and\ninsecurity', 'Neighbourhood'], '#009E73', '#E0F3EE'),
          ('5  Modelling', ['Descriptive and\nbivariate analysis', 'Cumulative-logit\nmodels M1–M4', 'Block-removal\ntests'], '#CC79A7', '#F7EAF2'),
          ('6  Inference and\nrobustness', ['Wild cluster score\nbootstrap; jackknife', 'Random intercept\n(ICC, MOR)', 'Ward-grouped CV;\ncalibration', 'Sensitivity\nS1–S13'], '#6B6B6B', '#F1F1F1'),
          ('7  Outputs', ['Odds ratios', 'Average marginal\neffects', 'Predicted\nprobabilities', 'Hypothesis\nassessment'], AGREE, AGREE_TINT)]
w, gap, x0, top, H = 158, 25, 20, 30, 480
for k, (title, items, col, tint) in enumerate(stages):
    x = x0 + k * (w + gap)
    d.lane(f'S{k}', x, top, w, H, title, col, tint, fs=13, hh=52)
    n = len(items); avail = H - 52 - 24; bh = 66 if n == 4 else 84; sp = (avail - n * bh) / (n + 1)
    for j, it in enumerate(items):
        y = top + 52 + 12 + sp + j * (bh + sp)
        d.node(f'S{k}_{j}', x + 12, y, w - 24, bh, it, fill='#FFFFFF', stroke='#D0D0D0', sw=1, fs=12.5, rounded=7)
    if k < 6:
        d.edge([(x + w, top + H / 2 + 26), (x + w + gap, top + H / 2 + 26)], color=SOFT, sw=2)
d.node('O', 20, 532, 1260, 46, 'Outcome: intention to move (‘often feel like leaving this house’; disagree, neutral, agree).   The analysis estimates associations, not causal effects.',
       fill='#F7F7F7', stroke='#CFCFCF', sw=1, fs=12.5, color='#3A3A3A', rounded=8)
save(d, 'Figure_2')

# ================= Figure 9: empirical framework =================
d = Diagram(1300, 820, 'Figure 9 – Empirical framework')
def cls(v): return 'robust' if v in {'housing', 'rentdis', 'overcrowd'} else ('fragile' if v in {'evict', 'service', 'inc30p'} else 'none')
SH = {'edu': 'Head’s education', 'inc2130': 'Income 21–30K', 'inc30p': 'Income > 30K', 'housing': 'Reported housing problems',
      'overcrowd': 'Overcrowding in the house', 'ppb': 'Persons per bedroom', 'rentdis': 'Rent dissatisfaction', 'evict': 'Perceived eviction risk',
      'lrent': 'Monthly rent (doubling)', 'deed': 'Formal deed', 'deednp': 'Deed ‘not possible’', 'service': 'Service problems†',
      'monsoon': 'Monsoon unlivability', 'distance': 'Distance to services', 'econ': 'Relative economic disadvantage'}
content = [('household', 'Household (controls)', ['inc30p', 'edu', 'inc2130'], False),
           ('dwelling', 'Dwelling  (H1)', ['housing', 'overcrowd', 'ppb'], True),
           ('rental', 'Rental arrangements and insecurity  (H2, H3)', ['rentdis', 'evict', 'lrent', 'deed', 'deednp'], True),
           ('neigh', 'Neighbourhood  (H4)', ['service', 'monsoon', 'distance', 'econ'], False)]
y = 20; rowh = 30
for b, title, vs, strong in content:
    h = 44 + len(vs) * rowh + 12
    d.lane('L' + b, 20, y, 720, h, title, BLK[b], TINT[b], fs=14, hh=36)
    for k, v in enumerate(vs):
        ry = y + 44 + k * rowh; r = M4[v]; c = cls(v)
        fill = {'robust': INK, 'fragile': '#FFFFFF', 'none': '#D3D3D3'}[c]; ec = {'robust': INK, 'fragile': INK, 'none': '#A0A0A0'}[c]
        tc = INK if c != 'none' else '#7A7A7A'
        d.node(f'B{v}', 36, ry + 7, 16, 16, '', fill=fill, stroke=ec, sw=1.6, shape='ellipse')
        d.node(f'N{v}', 60, ry, 400, rowh, SH[v], shape='text', fs=13.5, align='left', color=tc, spacing=2)
        d.node(f'V{v}', 460, ry, 268, rowh, f"OR {r['OR']:.2f}  ({r['boot_lo']:.2f}–{r['boot_hi']:.2f})", shape='text', fs=13.5,
               align='right', color=tc, spacing=4)
    cy = y + h / 2
    xt = {'household': 835, 'dwelling': 800, 'rental': 800, 'neigh': 835}[b]
    ey = {'household': 285, 'dwelling': 330, 'rental': 385, 'neigh': 430}[b]
    d.edge([(740, cy), (xt, cy), (xt, ey), (880, ey)], color=BLK[b], sw=3 if strong else 1.4, dashed=not strong)
    y += h + 16
d.node('OUT', 880, 230, 390, 250, '', fill=AGREE_TINT, stroke=AGREE, sw=2, rounded=14)
d.text(1075, 290, 'Intention to move', fs=20, bold=True)
d.text(1075, 345, '‘Often feel like leaving this house’', fs=14, italic=True, color='#444444')
d.text(1075, 395, f"Between wards: ICC {SN['S1_var']['icc']:.2f}, MOR {SN['S1_var']['mor']:.2f}", fs=13.5, color='#444444')
d.text(1075, 432, 'n = 663 households, 31 wards', fs=13.5, color='#444444')
ly = y + 14
for x, f, e, t in [(36, INK, INK, 'Clear in M4 and in every check'), (330, '#FFFFFF', INK, 'Clear in M4, less secure in some checks'),
                   (700, '#D3D3D3', '#A0A0A0', 'No clear association')]:
    d.node(f'leg{x}', x, ly - 8, 16, 16, '', fill=f, stroke=e, sw=1.6, shape='ellipse'); d.text(x + 26, ly, t, fs=13, align='left')
d.node('FN', 20, ly + 22, 1250, 50, '† Carried by the road condition near the house; drainage and waste disposal show no association (OR 1.08, 0.71–1.65).  '
       'Solid arrows: blocks with a clear incremental contribution; dashed: little or none.\nOdds ratios per scale point from M4 with 95% test-inversion '
       'wild cluster bootstrap intervals; associations are cross-sectional and imply no causal direction.',
       shape='text', fs=11.5, color='#4A4A4A', align='left', spacing=2)
d.H = int(ly + 80)
save(d, 'Figure_9')

# ================= Graphical abstract =================
d = Diagram(1328, 720, 'Graphical abstract')
d.text(664, 36, 'What is tied to tenants’ intention to move?  Khulna, Bangladesh', fs=26, bold=True)
d.lane('GS', 24, 80, 250, 560, 'Tenant survey', '#6B6B6B', '#F3F4F6', fs=20, hh=46)
d.node('GS1', 40, 150, 218, 470, '713 households\n31 wards\n\nOrdinal models\nwith ward-clustered\ninference', shape='text', fs=19, color='#333333')
rows = [('dwelling', 'Dwelling', 'Housing problems   OR 2.8\nCrowding in the house   OR 1.8', True),
        ('rental', 'Tenancy, as perceived', 'Rent dissatisfaction   OR 2.2\nEviction risk   OR 1.8', True),
        ('rental', 'Tenancy, formal', 'Rent level and written deed:\nno clear association', False),
        ('neigh', 'Neighbourhood', 'Road near house only;\ndrainage and waste: none', False)]
for k, (b, t, s, strong) in enumerate(rows):
    y = 80 + k * 143
    d.lane(f'G{k}', 320, y, 560, 128, t, BLK[b], TINT[b] if strong else '#FFFFFF', fs=19, hh=40, sw=2.4 if strong else 1.2)
    d.node(f'GT{k}', 336, y + 44, 528, 80, s, shape='text', fs=18, color=INK if strong else '#6E6E6E')
    d.edge([(880, y + 64), (968, y + 64)], color=BLK[b], sw=3.4 if strong else 1.5, dashed=not strong)
d.node('GO', 968, 80, 336, 560, '', fill=AGREE_TINT, stroke=AGREE, sw=2.6, rounded=18)
d.text(1136, 200, 'Intention\nto move', fs=30, bold=True)
d.text(1136, 430, 'Judgements of the\ndwelling and rent\nmatter more than\nrent level, contract type\nor municipal services', fs=19, color='#333333')
d.text(664, 682, 'Cross-sectional associations among surveyed tenants; OR = odds ratio per scale point.', fs=16, color='#555555')
save(d, 'Graphical_abstract')
