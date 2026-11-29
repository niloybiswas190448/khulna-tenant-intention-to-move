"""Regenerate Figures 5, 7, 8, 9 and S1–S3 from the re-estimated outputs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, json
sys.stdout.reconfigure(encoding='utf-8')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import NullLocator, NullFormatter
from core import *
DATA, ANA, OUT = arg(1, DATA), arg(2, OUTPUTS), arg(3, FIGURES)
os.makedirs(OUT, exist_ok=True)
R = json.load(open(f'{ANA}/results.json', encoding='utf-8')); SN = json.load(open(f'{ANA}/sens.json', encoding='utf-8'))
X3 = json.load(open(f'{ANA}/extra3.json', encoding='utf-8'))
a = analytic(build(DATA, 'perception_living_09_bad_road_condition')); y = a.y.values; g = a.ward.values; n = len(a)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9a9a9a', 'axes.labelcolor': '#1f1f1f', 'xtick.color': '#444444', 'ytick.color': '#444444'})
INK, MUTED, GRID = '#1f1f1f', '#8a8a8a', '#e6e6e6'
BLK = {'household': '#0072B2', 'dwelling': '#E69F00', 'rental': '#009E73', 'neigh': '#CC79A7'}
CAT = ['#0072B2', '#9a9a9a', '#D55E00']  # disagree, neutral, agree
def save(fig, name):
    fig.savefig(f'{OUT}/{name}', dpi=600, bbox_inches='tight'); plt.close(fig); print('saved', name)
def logx(ax, ticks):
    ax.set_xscale('log'); ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks])
X = a[M4].values; m = OLogit(X, y); par, _ = m.fit(); V = cluster_vcov(m, par, g)
rng = np.random.default_rng(11); draws = rng.multivariate_normal(par, V, 2000)
NAME = {'housing': 'Reported housing problems', 'rentdis': 'Rent dissatisfaction', 'evict': 'Eviction risk',
        'service': 'Service problems', 'overcrowd': 'Overcrowding (house)'}
MAIN = ['housing', 'rentdis', 'overcrowd', 'evict', 'service']

# ---------------- Figure 5: model fit
T3 = R['T3_overcrowd_dwelling']; T0 = R['T3_original']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={'wspace': 0.35})
xs = np.arange(4); lab = ['M1\nHousehold', 'M2\n+ Dwelling', 'M3\n+ Rental', 'M4\n+ Neighbourhood']
ax1.plot(xs, [r['AUC'] for r in T3], 'o-', color=INK, lw=2, ms=7, label='In-sample')
ax1.plot(xs, [r['CV'] for r in T3], 's-', color=BLK['household'], lw=2, ms=7, label='Ward-grouped CV (mean)')
ax1.vlines(xs, [r['CVlo'] for r in T3], [r['CVhi'] for r in T3], color=BLK['household'], lw=1.4)
for x, r in zip(xs, T3): ax1.annotate(f"{r['CV']:.3f}", (x, r['CV']), xytext=(6, -12), textcoords='offset points', fontsize=7.5, color='#444444')
ax1.set_xticks(xs); ax1.set_xticklabels(lab); ax1.set_ylabel('AUC for the agree category'); ax1.set_ylim(0.74, 0.96)
ax1.grid(axis='y', color=GRID, lw=0.6); ax1.legend(frameon=False, loc='lower right', fontsize=7.5)
ax1.set_title('(a) Discrimination of the sequential models', loc='left', fontsize=9)
blocks = ['household', 'dwelling', 'rental', 'neigh']; bl = ['Household', 'Dwelling', 'Rental and\ninsecurity', 'Neighbourhood']
w = 0.36; yy = np.arange(4)
ax2.barh(yy - w / 2, [r['dAIC'] for r in T3], height=w, color=[BLK[b] for b in blocks], edgecolor='white', lw=1.5, label='ΔAIC')
ax2.barh(yy + w / 2, [r['dBIC'] for r in T3], height=w, color='white', edgecolor=[BLK[b] for b in blocks], lw=1.5, hatch='////', label='ΔBIC')
for i, r in enumerate(T3):
    ax2.text(max(r['dAIC'], 0) + 1, i - w / 2, f"{r['dAIC']:+.1f}".replace('-', '−'), va='center', fontsize=7.5)
    ax2.text(max(r['dBIC'], 0) + 1, i + w / 2, f"{r['dBIC']:+.1f}".replace('-', '−'), va='center', fontsize=7.5)
ax2.axvline(0, color=MUTED, lw=0.9); ax2.set_yticks(yy); ax2.set_yticklabels(bl); ax2.invert_yaxis()
ax2.set_xlabel('Change when the block is removed from M4\n(positive favours keeping the block)'); ax2.grid(axis='x', color=GRID, lw=0.6)
ax2.text(0.98, 0.02, f"Pre-specified assignment (overcrowding\nin neighbourhood): ΔAIC {T0[3]['dAIC']:+.1f}, ΔBIC {T0[3]['dBIC']:+.1f}", transform=ax2.transAxes,
         ha='right', va='bottom', fontsize=7, color='#555555')
ax2.legend(frameon=False, loc='center right', fontsize=7.5); ax2.set_xlim(-15, 60)
ax2.set_title('(b) Contribution of each block (overcrowding in dwelling block)', loc='left', fontsize=9)
save(fig, 'Figure5_revised.png')

# ---------------- Figure 7: adjusted probabilities
fig, axs = plt.subplots(1, 5, figsize=(11, 2.9), sharey=True, gridspec_kw={'wspace': 0.12})
for ax, v in zip(axs, MAIN):
    j = M4.index(v); grid = np.linspace(a[v].min(), 5, 25)
    est = np.zeros((len(grid), 3)); lo = np.zeros_like(est); hi = np.zeros_like(est)
    for gi, val in enumerate(grid):
        Xv = X.copy(); Xv[:, j] = val
        est[gi] = m.probs(par, Xv).mean(0)
        sims = np.array([m.probs(d, Xv).mean(0) for d in draws[:400]])
        lo[gi], hi[gi] = np.percentile(sims, 2.5, 0), np.percentile(sims, 97.5, 0)
    for k, nm in enumerate(['Disagree', 'Neutral', 'Agree']):
        ax.fill_between(grid, lo[:, k] * 100, hi[:, k] * 100, color=CAT[k], alpha=0.18, lw=0)
        ax.plot(grid, est[:, k] * 100, color=CAT[k], lw=2, label=nm)
    ax.set_title(NAME[v], fontsize=8.5, loc='left'); ax.set_xlabel('Score (1–5)'); ax.set_xticks([1, 2, 3, 4, 5])
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_ylim(0, 100)
axs[0].set_ylabel('Average predicted probability (%)'); axs[0].legend(frameon=False, fontsize=7.5, loc='center left')
save(fig, 'Figure7_revised.png')

# ---------------- Figure 8: sensitivity
spec = [('S0 Primary (M4)', None), ('S1 Random intercept', 'S1'), ('S2 Jackknife', 'S2'), ('S3 Without low rents', 'S3'),
        ('S4 Plus floor area', 'S4'), ('S5 Rent gap', 'S5'), ('S5b Rent gap clipped', 'S5b'), ('S7 Binary outcome', 'S7'),
        ('S8 Without duplicate', 'S8'), ('S9 Extended controls', 'S9pub'), ('S10 Partial odds', 'S10'), ('S11 Area road item', 'S11'),
        ('S12 Drainage + waste only', 'S12'), ('S13 Ridge (point only)', 'S13')]
M4r = {r['var']: r for r in R['M4']}
pub = {  # published values for rows not exactly re-estimated with intervals (S2 jackknife from results; S3/S7/S8 verified = published)
 'S3': {'housing': [2.92, 1.91, 4.46], 'rentdis': [2.22, 1.64, 3.01], 'evict': [1.72, 1.24, 2.37], 'service': [2.00, 1.15, 3.47], 'overcrowd': [1.72, 1.27, 2.32]},
 'S7': {'housing': [3.69, 1.84, 7.41], 'rentdis': [2.83, 1.64, 4.89], 'evict': [1.46, 0.86, 2.49], 'service': [1.71, 0.84, 3.50], 'overcrowd': [2.10, 1.26, 3.51]},
 'S8': {'housing': [2.82, 1.87, 4.25], 'rentdis': [2.20, 1.64, 2.94], 'evict': [1.77, 1.27, 2.46], 'service': [1.87, 1.12, 3.12], 'overcrowd': [1.78, 1.32, 2.38]},
 'S10': {'housing': [2.97, 1.91, 4.63], 'rentdis': [2.21, 1.64, 2.98], 'evict': [1.80, 1.30, 2.49], 'service': [1.86, 1.13, 3.06], 'overcrowd': [1.82, 1.35, 2.45]},
 'S9pub': {'housing': [2.60, 1.71, 3.95], 'rentdis': [2.09, 1.57, 2.80], 'evict': [1.72, 1.21, 2.46], 'service': [1.83, 1.08, 3.10], 'overcrowd': [1.74, 1.28, 2.38]},
}
def val(key, v):
    if key is None: r = M4r[v]; return [r['OR'], r['cr_lo'], r['cr_hi']]
    if key == 'S2': r = M4r[v]; return [r['OR'], r['jk_lo'], r['jk_hi']]
    if key in pub: return pub[key].get(v)
    if key in ('S11', 'S12'): return X3[key][v]
    if key == 'S13': return [R['ridge']['OR'][v], None, None]
    d = SN[key]; return d.get(v)
fig, axs = plt.subplots(1, 5, figsize=(11.5, 4.4), sharey=True, gridspec_kw={'wspace': 0.1})
for ax, v in zip(axs, MAIN):
    for i, (nm, key) in enumerate(spec):
        t = val(key, v)
        if t is None: continue
        col = INK if i == 0 else (BLK['neigh'] if key in ('S11', 'S12') else '#555555')
        if t[1] is not None:
            ax.plot([t[1], t[2]], [i, i], color=col, lw=1.4)
        ax.plot(t[0], i, 'o' if t[1] is not None else 'D', ms=5, color=col, mfc=col if t[1] is not None else 'white')
    ax.axvline(1, color=MUTED, ls='--', lw=0.9); logx(ax, [0.5, 1, 2, 4]); ax.set_xlim(0.6, 8)
    ax.set_title(NAME[v], fontsize=8.5, loc='left'); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_xlabel('Odds ratio (log scale)')
axs[0].set_yticks(range(len(spec))); axs[0].set_yticklabels([s for s, _ in spec]); axs[0].invert_yaxis(); axs[0].tick_params(axis='y', length=0)
save(fig, 'Figure8_revised.png')

# ---------------- Figure 9: empirical framework
fig, ax = plt.subplots(figsize=(10, 5.6)); ax.set_xlim(0, 10); ax.set_ylim(-1.9, 10); ax.axis('off')
def cls(v):
    robust = {'housing', 'rentdis', 'overcrowd'}; fragile = {'evict', 'service', 'inc30p'}
    return 'robust' if v in robust else ('fragile' if v in fragile else 'none')
content = [('household', 'Household (controls)', ['edu', 'inc2130', 'inc30p']),
           ('dwelling', 'Dwelling (H1)', ['housing', 'overcrowd', 'ppb']),
           ('rental', 'Rental arrangements and insecurity (H2, H3)', ['rentdis', 'evict', 'lrent', 'deed', 'deednp']),
           ('neigh', 'Neighbourhood (H4)', ['service', 'monsoon', 'distance', 'econ'])]
SH = {'edu': 'Head’s education', 'inc2130': 'Income 21–30K', 'inc30p': 'Income > 30K', 'housing': 'Reported housing problems',
      'overcrowd': 'Overcrowding in the house', 'ppb': 'Persons per bedroom', 'rentdis': 'Rent dissatisfaction', 'evict': 'Perceived eviction risk',
      'lrent': 'Monthly rent (doubling)', 'deed': 'Formal deed', 'deednp': 'Deed ‘not possible’', 'service': 'Service problems*',
      'monsoon': 'Monsoon unlivability', 'distance': 'Distance to services', 'econ': 'Relative economic disadvantage'}
ytop = [9.6, 7.2, 4.9, 2.0]; heights = [1.9, 1.9, 2.6, 2.2]
for (b, title, vs), yt, hgt in zip(content, ytop, heights):
    box = FancyBboxPatch((0.2, yt - hgt), 5.6, hgt, boxstyle='round,pad=0.02,rounding_size=0.12', fc='white', ec=BLK[b], lw=1.6)
    ax.add_patch(box); ax.text(0.4, yt - 0.3, title, fontweight='bold', color=INK, fontsize=9, va='center')
    for k, v in enumerate(vs):
        yy_ = yt - 0.75 - k * 0.42; r = M4r[v]; c = cls(v)
        mk = dict(robust=dict(mfc=INK, mec=INK), fragile=dict(mfc='white', mec=INK), none=dict(mfc='#cfcfcf', mec='#9a9a9a'))[c]
        ax.plot(0.55, yy_, 'o', ms=7, mew=1.4, **mk)
        ax.text(0.8, yy_, SH[v], va='center', fontsize=8.3, color=INK if c != 'none' else '#777777')
        ax.text(5.6, yy_, f"OR {r['OR']:.2f} ({r['boot_lo']:.2f}–{r['boot_hi']:.2f})", va='center', ha='right', fontsize=8, color=INK if c != 'none' else '#777777')
    arr = FancyArrowPatch((5.85, yt - hgt / 2), (7.2, 5.0), arrowstyle='-|>', mutation_scale=12, color=BLK[b],
                          lw=2.2 if b in ('dwelling', 'rental') else 1.0, ls='-' if b in ('dwelling', 'rental') else '--')
    ax.add_patch(arr)
ob = FancyBboxPatch((7.2, 4.1), 2.6, 1.8, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#f4f4f4', ec=INK, lw=1.4)
ax.add_patch(ob); ax.text(8.5, 5.5, 'Intention to move', ha='center', fontweight='bold', fontsize=9.5)
ax.text(8.5, 4.65, '‘often feel like leaving\nthis house’ (3 levels)', ha='center', fontsize=7.8, color='#444444')
ax.text(8.5, 3.6, f"Wards: ICC {SN['S1_var']['icc']:.2f}, MOR {SN['S1_var']['mor']:.2f}", ha='center', fontsize=7.8, color='#444444')
leg_y = -0.75
for xx, c, t in [(0.3, dict(mfc=INK, mec=INK), 'Clear in M4 and in every check'), (3.3, dict(mfc='white', mec=INK), 'Clear in M4, less secure in some checks'),
                 (6.8, dict(mfc='#cfcfcf', mec='#9a9a9a'), 'No clear association')]:
    ax.plot(xx, leg_y, 'o', ms=7, mew=1.4, **c); ax.text(xx + 0.2, leg_y, t, va='center', fontsize=7.8)
ax.text(0.2, -1.15, '* Carried by the road condition near the house; drainage and waste disposal show no association (OR 1.08, 0.71–1.65). '
        'Solid arrows: blocks with clear incremental contribution; dashed: little or none.\nOdds ratios from M4 with 95% test-inversion wild cluster bootstrap intervals; '
        'associations are cross-sectional and imply no causal direction.', fontsize=7, color='#555555', va='top')
save(fig, 'Figure9_revised.png')

# ---------------- Figure S1: AMEs across M2–M4
D2 = M4[:5] + ['overcrowd']; D3 = D2 + M4[5:10]; D4 = D3 + [c for c in M4[10:] if c != 'overcrowd']
seqs = [('M2', D2), ('M3', D3), ('M4', D4)]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
off = {'M2': -0.22, 'M3': 0, 'M4': 0.22}; shade = {'M2': '#bdbdbd', 'M3': '#7a7a7a', 'M4': INK}
for mname, cols in seqs:
    mm = OLogit(a[cols].values, y); pp, _ = mm.fit(); VV = cluster_vcov(mm, pp, g); dd = rng.multivariate_normal(pp, VV, 500)
    for i, v in enumerate(MAIN):
        if v not in cols: continue
        j = cols.index(v); Xc = a[cols].values; X1 = Xc.copy(); X1[:, j] += 1
        f = lambda p_: (mm.probs(p_, X1)[:, 2] - mm.probs(p_, Xc)[:, 2]).mean() * 100
        e = f(pp); s = np.array([f(d) for d in dd]); lo_, hi_ = np.percentile(s, [2.5, 97.5])
        ax.plot([lo_, hi_], [i + off[mname]] * 2, color=shade[mname], lw=1.6)
        ax.plot(e, i + off[mname], 'o', ms=6, color=shade[mname], label=mname if i == 0 or (mname in ('M4',) and v == 'overcrowd' and False) else None)
ax.axvline(0, color=MUTED, ls='--', lw=0.9); ax.set_yticks(range(len(MAIN))); ax.set_yticklabels([NAME[v] for v in MAIN]); ax.invert_yaxis()
ax.set_xlabel('Average marginal effect on P(agree), percentage points (95% CI)'); ax.grid(axis='x', color=GRID, lw=0.6)
h, l = ax.get_legend_handles_labels(); ax.legend(h, l, frameon=False, fontsize=7.5, loc='lower right'); ax.tick_params(axis='y', length=0)
save(fig, 'FigureS1_revised.png')

# ---------------- Figure S2: out-of-sample calibration (five risk groups)
G_ = np.unique(g); pred = np.zeros(n)
for f_ in np.array_split(np.random.default_rng(900).permutation(G_), 5):
    te = np.isin(g, f_); mm = OLogit(X[~te], y[~te]); pp, _ = mm.fit(); pred[te] = mm.probs(pp, X[te])[:, 2]
q = np.quantile(pred, [0.2, 0.4, 0.6, 0.8]); grp = np.digitize(pred, q)
fig, ax = plt.subplots(figsize=(4.4, 4.2))
from scipy.stats import norm
for k in range(5):
    s = grp == k; ob = (y[s] == 2).mean(); nk = s.sum(); z = 1.96
    c_ = (ob + z * z / (2 * nk)) / (1 + z * z / nk); hw = z * np.sqrt(ob * (1 - ob) / nk + z * z / (4 * nk * nk)) / (1 + z * z / nk)
    ax.plot([pred[s].mean() * 100] * 2, [(c_ - hw) * 100, (c_ + hw) * 100], color=BLK['household'], lw=1.4)
    ax.plot(pred[s].mean() * 100, ob * 100, 'o', ms=7, color=BLK['household'])
ax.plot([0, 60], [0, 60], color=MUTED, ls='--', lw=0.9); ax.set_xlim(0, 60); ax.set_ylim(0, 60)
ax.set_xlabel('Mean predicted P(agree), % (out-of-sample)'); ax.set_ylabel('Observed share agreeing, % (95% Wilson CI)')
ax.text(2, 55, f"Calibration slope {R['cv_calib_slope']:.2f}", fontsize=8); ax.grid(color=GRID, lw=0.6)
save(fig, 'FigureS2_revised.png')

# ---------------- Figure S3: inference methods and ward removal
vs6 = ['housing', 'rentdis', 'evict', 'service', 'overcrowd', 'inc30p']
Hi = np.linalg.inv(m.hessian(par)); semb = np.sqrt(np.diag(Hi))[2:]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={'wspace': 0.08})
meth = [('Model-based', '#bdbdbd'), ('Cluster-robust', '#7a7a7a'), ('Score bootstrap', BLK['household']), ('Jackknife', BLK['dwelling'])]
for i, v in enumerate(vs6 + []):
    r = M4r[v]; j = M4.index(v); b = par[2 + j]
    ivs = [(np.exp(b - 1.96 * semb[j]), np.exp(b + 1.96 * semb[j])), (r['cr_lo'], r['cr_hi']), (r['boot_lo'], r['boot_hi']), (r['jk_lo'], r['jk_hi'])]
    for k, ((lo_, hi_), (mn_, col)) in enumerate(zip(ivs, meth)):
        yy_ = i + (k - 1.5) * 0.17; ax1.plot([lo_, hi_], [yy_, yy_], color=col, lw=1.8, label=mn_ if i == 0 else None); ax1.plot(r['OR'], yy_, '|', color=col, ms=6)
    est = np.exp(np.array(SN['jk_est'])[:, j]); ax2.plot(est, np.full(len(est), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(est)), 'o', ms=3, color=INK, alpha=0.6)
    ax2.plot(r['OR'], i, '|', ms=14, color=BLK['household'], mew=2)
for ax in (ax1, ax2):
    ax.axvline(1, color=MUTED, ls='--', lw=0.9); logx(ax, [0.2, 0.5, 1, 2, 4]); ax.grid(axis='x', color=GRID, lw=0.6)
ax1.set_xlim(0.12, 6); ax2.set_xlim(0.25, 4)
ax1.set_yticks(range(6)); ax1.set_yticklabels([NAME.get(v, 'Income > 30K (ref. ≤ 20K)') for v in vs6]); ax1.invert_yaxis(); ax1.tick_params(axis='y', length=0)
ax1.legend(frameon=False, fontsize=7, loc='upper left'); ax1.set_xlabel('Odds ratio, 95% interval by method (log scale)')
ax2.set_xlabel('Odds ratio with each of 31 wards removed (log scale)')
ax1.set_title('(a) Intervals by inference method', loc='left', fontsize=9); ax2.set_title('(b) Influence of single wards', loc='left', fontsize=9)
save(fig, 'FigureS3_revised.png')
