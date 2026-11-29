"""Revised Figure 6: forest plot of M4 odds ratios (test-inversion bootstrap CIs) and AMEs (cluster bootstrap)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import LABEL
R = json.load(open(arg(1, os.path.join(OUTPUTS, 'results.json')), encoding='utf-8')); OUT = arg(3, os.path.join(FIGURES, 'Figure_6.png'))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
M4 = {r['var']: r for r in R['M4']}; AME = {r['var']: r for r in R['AME']}
groups = [('Household', ['edu', 'inc2130', 'inc30p']),
          ('Dwelling', ['ppb', 'housing', 'overcrowd']),
          ('Rental arrangements and insecurity', ['lrent', 'rentdis', 'deed', 'deednp', 'evict']),
          ('Neighbourhood', ['service', 'distance', 'monsoon', 'econ'])]
HYP = {'ppb': 'H1', 'housing': 'H1', 'lrent': 'H3', 'rentdis': 'H3', 'deed': 'H2', 'deednp': 'H2', 'evict': 'H2', 'service': 'H4', 'monsoon': 'H4'}
lab = dict(LABEL); lab['overcrowd'] = 'Perceived overcrowding in the house (+1 point)'; lab['econ'] = 'Relative economic disadvantage (+1 point)'
INK, MUTED, GRID = '#1f1f1f', '#8a8a8a', '#e3e3e3'
rows = []; ypos = 0; heads = []
for gname, vs in groups:
    heads.append((ypos, gname)); ypos += 1
    for v in vs: rows.append((ypos, v)); ypos += 1
    ypos += 0.4
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 6.6), sharey=True, gridspec_kw={'width_ratios': [1.15, 1], 'wspace': 0.06})
for y, v in rows:
    r = M4[v]; clear = r['boot_lo'] > 1 or r['boot_hi'] < 1
    c = INK if clear else MUTED
    ax1.plot([r['boot_lo'], r['boot_hi']], [y, y], color=c, lw=1.6, solid_capstyle='round')
    ax1.plot(r['OR'], y, 'o', ms=6, mfc=c if clear else 'white', mec=c, mew=1.4)
    a = AME[v]; clear2 = a['lo'] > 0 or a['hi'] < 0; c2 = INK if clear2 else MUTED
    ax2.plot([a['lo'], a['hi']], [y, y], color=c2, lw=1.6, solid_capstyle='round')
    ax2.plot(a['ame'], y, 'o', ms=6, mfc=c2 if clear2 else 'white', mec=c2, mew=1.4)
ax1.set_xscale('log'); ax1.axvline(1, color=MUTED, lw=0.9, ls='--')
from matplotlib.ticker import NullFormatter, NullLocator; ax1.xaxis.set_minor_locator(NullLocator()); ax1.xaxis.set_minor_formatter(NullFormatter()); ax1.set_xticks([0.2, 0.5, 1, 2, 5]); ax1.set_xticklabels(['0.2', '0.5', '1', '2', '5']); ax1.set_xlim(0.12, 6)
ax2.axvline(0, color=MUTED, lw=0.9, ls='--'); ax2.set_xlim(-13, 14)
ax1.set_yticks([y for y, _ in rows]); ax1.set_yticklabels([lab[v] + (f'  [{HYP[v]}]' if v in HYP else '') for _, v in rows])
for y, g in heads:
    ax1.text(0.12 / 1.0, y, g, transform=ax1.get_yaxis_transform(), ha='right', fontweight='bold', va='center') if False else None
    ax1.annotate(g, xy=(0, y), xycoords=('axes fraction', 'data'), xytext=(-8, 0), textcoords='offset points', ha='right', va='center', fontweight='bold')
ax1.invert_yaxis()
for ax in (ax1, ax2):
    ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(GRID); ax.tick_params(axis='y', length=0)
ax1.set_xlabel('Odds ratio, higher intention category (log scale)')
ax2.set_xlabel('Average marginal effect on P(agree), percentage points')
ax1.set_title('(a) Odds ratios, 95% test-inversion wild cluster bootstrap CI', loc='left', fontsize=9)
ax2.set_title('(b) Average marginal effects, 95% cluster bootstrap CI', loc='left', fontsize=9)
fig.text(0.01, 0.01, 'Filled markers: interval excludes the null; open markers: interval includes it. n = 663 households, 31 wards. '
         'Overcrowding is shown in the dwelling block (item: ‘too many people live in the house’).', fontsize=7.5, color='#555555')
fig.savefig(OUT, dpi=600, bbox_inches='tight'); print('saved', OUT)
