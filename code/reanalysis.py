import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, json, time
sys.stdout.reconfigure(encoding='utf-8')
from core import *
from infer import *
from scipy.stats import chi2
DATA = arg(1, DATA); OUT = arg(3, os.path.join(OUTPUTS, 'results.json'))
R = {}
o = build(DATA, 'perception_living_09_bad_road_condition'); a = analytic(o)
g = a.ward.values; y = a.y.values; n = len(a); lnn = np.log(n)

# ------------------------------------------------------------------ A1: M4 with test-inverted CIs
X = a[M4].values; m = OLogit(X, y); sb = ScoreBoot(m, g)
par = sb.full; b = par[2:]
Vcr = cluster_vcov(m, par, g); se_cr = np.sqrt(np.diag(Vcr))[2:]
jk_est, Vjk = jackknife(X, y, g, start=par); se_jk = np.sqrt(np.diag(Vjk))
from scipy.stats import t as tdist
tq = tdist.ppf(0.975, 30)
rows = []
for j, v in enumerate(M4):
    p, t = sb.pvalue(j)
    lo, hi = sb.ci(j, se=se_cr[j])
    rows.append(dict(var=v, OR=np.exp(b[j]), boot_lo=np.exp(lo), boot_hi=np.exp(hi), p_boot=p,
                     cr_lo=np.exp(b[j] - 1.96 * se_cr[j]), cr_hi=np.exp(b[j] + 1.96 * se_cr[j]),
                     jk_lo=np.exp(b[j] - tq * se_jk[j]), jk_hi=np.exp(b[j] + tq * se_jk[j])))
    print(f"{v:10s} OR {np.exp(b[j]):.2f} boot-inv {np.exp(lo):.2f}–{np.exp(hi):.2f} p={p:.3f} | CR {rows[-1]['cr_lo']:.2f}–{rows[-1]['cr_hi']:.2f} | JK {rows[-1]['jk_lo']:.2f}–{rows[-1]['jk_hi']:.2f}")
R['M4'] = rows
R['M4_ll'] = sb.ll; R['M4_aic'] = -2 * sb.ll + 2 * len(par)

# ------------------------------------------------------------------ AMEs (+1 unit / 0→1), cluster pairs bootstrap
def ame(par, Xm, j, binary):
    X1 = Xm.copy(); X0 = Xm.copy()
    if binary: X1[:, j] = 1; X0[:, j] = 0
    else: X1[:, j] = X1[:, j] + 1
    mm = OLogit(Xm, y)
    return (mm.probs(par, X1)[:, 2] - mm.probs(par, X0)[:, 2]).mean() * 100
BIN = {'inc2130', 'inc30p', 'deed', 'deednp'}
ame_hat = [ame(par, X, j, v in BIN) for j, v in enumerate(M4)]
rng = np.random.default_rng(7); G = np.unique(g); idx = {c: np.where(g == c)[0] for c in G}
AB = []
t0 = time.time()
for r in range(999):
    cs = rng.choice(G, len(G), replace=True)
    ii = np.concatenate([idx[c] for c in cs])
    Xb, yb = X[ii], y[ii]
    mb = OLogit(Xb, yb); pb, _ = mb.fit(start=par)
    out = []
    for j, v in enumerate(M4):
        X1 = Xb.copy(); X0 = Xb.copy()
        if v in BIN: X1[:, j] = 1; X0[:, j] = 0
        else: X1[:, j] += 1
        out.append((mb.probs(pb, X1)[:, 2] - mb.probs(pb, X0)[:, 2]).mean() * 100)
    AB.append(out)
AB = np.array(AB)
R['AME'] = [dict(var=v, ame=ame_hat[j], lo=np.percentile(AB[:, j], 2.5), hi=np.percentile(AB[:, j], 97.5)) for j, v in enumerate(M4)]
for r_ in R['AME']: print(f"AME {r_['var']:10s} {r_['ame']:+.1f} ({r_['lo']:+.1f} to {r_['hi']:+.1f})")
print('pairs bootstrap secs', round(time.time() - t0))

# ------------------------------------------------------------------ Table 3: sequential models, block removal, CV AUC
def fitll(cols):
    mm = OLogit(a[cols].values, y); p_, ll_ = mm.fit(); return mm, p_, ll_

def auc(score, yy):
    pos = score[yy == 2]; neg = score[yy != 2]
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def cv_auc(cols, reps=20):
    vals = []
    for rep in range(reps):
        rr = np.random.default_rng(100 + rep); wards = rr.permutation(G); folds = np.array_split(wards, 5)
        pred = np.zeros(n)
        for f in folds:
            te = np.isin(g, f); mm = OLogit(a.loc[~te, cols].values, y[~te]); p_, _ = mm.fit()
            pred[te] = mm.probs(p_, a.loc[te, cols].values)[:, 2]
        vals.append(auc(pred, y))
    return np.mean(vals), np.percentile(vals, 2.5), np.percentile(vals, 97.5)

def block_test(cols_full, block):
    """Cluster Wald test of a block with wild cluster score bootstrap p-value (restricted at 0)."""
    mm = OLogit(a[cols_full].values, y); pf, llf = mm.fit()
    J = [cols_full.index(c) for c in block]
    V = cluster_vcov(mm, pf, g); bb = pf[2:][J]; VJ = V[np.ix_([2 + k for k in J], [2 + k for k in J])]
    W = float(bb @ np.linalg.solve(VJ, bb))
    # restricted model drops the block
    rest = [c for c in cols_full if c not in block]
    mr = OLogit(a[rest].values, y); pr, llr = mr.fit()
    # embed restricted params in full parameter vector and compute score-bootstrap Wald
    prf = np.r_[pr[:2], np.zeros(len(cols_full))]
    for k, c in enumerate(rest): prf[2 + cols_full.index(c)] = pr[2 + k]
    S = mm.scores(prf); Sg = np.array([S[g == c].sum(0) for c in G]); Hi = np.linalg.inv(mm.hessian(prf))
    A = Hi[[2 + k for k in J]]; U = Sg @ A.T                      # G x q
    def stat(Ub):
        num = Ub.sum(0); C = Ub - Ub.mean(0); Vb = C.T @ C * len(G) / (len(G) - 1)
        return float(num @ np.linalg.solve(Vb, num))
    t_obs = stat(U)
    Wd = sb.W
    tb = np.array([stat(w[:, None] * U) for w in Wd])
    LR = 2 * (llf - llr); q = len(block)
    return dict(wald=W, df=q, p_boot=float(np.mean(tb >= t_obs)), LR=LR, dAIC=LR - 2 * q, dBIC=LR - q * lnn)

def table3(blocks, tag):
    order = ['household', 'dwelling', 'rental', 'neigh']; cols = []; out = []
    full = sum([blocks[k] for k in order], [])
    for k in order:
        cols = cols + blocks[k]
        mm, p_, ll_ = fitll(cols); kpar = len(p_)
        pr = mm.probs(p_)[:, 2]
        bt = block_test(full, blocks[k])
        cv = cv_auc(cols)
        out.append(dict(block=k, slopes=len(cols), AIC=-2 * ll_ + 2 * kpar, BIC=-2 * ll_ + kpar * lnn,
                        mcf=None, ll=ll_, AUC=auc(pr, y), CV=cv[0], CVlo=cv[1], CVhi=cv[2], **bt))
    ll0 = OLogit(np.zeros((n, 0)), y).fit()[1]
    for r_ in out: r_['mcf'] = 1 - r_['ll'] / ll0
    print('==', tag)
    for r_ in out:
        print(f"{r_['block']:9s} k={r_['slopes']:2d} AIC {r_['AIC']:.1f} BIC {r_['BIC']:.1f} R2 {r_['mcf']:.3f} AUC {r_['AUC']:.3f} CV {r_['CV']:.3f} ({r_['CVlo']:.3f}-{r_['CVhi']:.3f}) | remove: W {r_['wald']:.1f} ({r_['df']}) p {r_['p_boot']:.3f} dAIC {r_['dAIC']:+.1f} dBIC {r_['dBIC']:+.1f}")
    return out

R['T3_original'] = table3(BLOCKS, 'original blocks')
B2 = {'household': BLOCKS['household'], 'dwelling': BLOCKS['dwelling'] + ['overcrowd'], 'rental': BLOCKS['rental'],
      'neigh': ['service', 'distance', 'monsoon', 'econ']}
R['T3_overcrowd_dwelling'] = table3(B2, 'overcrowding in dwelling block')
B3 = {'household': BLOCKS['household'] + ['econ'], 'dwelling': BLOCKS['dwelling'] + ['overcrowd'], 'rental': BLOCKS['rental'],
      'neigh': ['service', 'distance', 'monsoon']}
R['T3_overcrowd_dwelling_econ_household'] = table3(B3, 'overcrowding dwelling + econ household')

# ------------------------------------------------------------------ Road-item sensitivity
a2 = analytic(build(DATA, 'perception_area_12_bad_roads'))
m2 = OLogit(a2[M4].values, a2.y.values); sb2 = ScoreBoot(m2, a2.ward.values)
V2 = cluster_vcov(m2, sb2.full, a2.ward.values); se2 = np.sqrt(np.diag(V2))[2:]
rr = []
for v in ['housing', 'rentdis', 'evict', 'service', 'overcrowd', 'inc30p']:
    j = M4.index(v); p, _ = sb2.pvalue(j); lo, hi = sb2.ci(j, se=se2[j])
    rr.append(dict(var=v, OR=np.exp(sb2.full[2 + j]), lo=np.exp(lo), hi=np.exp(hi), p=p))
    print(f"road-area {v:10s} OR {np.exp(sb2.full[2+j]):.2f} ({np.exp(lo):.2f}–{np.exp(hi):.2f}) p={p:.3f}")
R['road_area'] = rr
R['road_area_aic'] = -2 * sb2.ll + 2 * len(sb2.full)
# service scale using both road items? reliability-free check: correlation between items
R['road_corr'] = float(np.corrcoef(a['road_p'], a2['road_p'])[0, 1])
R['drain_waste_corr'] = float(np.corrcoef(a['drain_p'], a['waste_p'])[0, 1])
print('corr living-road vs area-road', R['road_corr'])

# ------------------------------------------------------------------ A3: ridge-penalised M4 (standardised slopes, lambda by ward-grouped CV)
Xs_mu = X.mean(0); Xs_sd = X.std(0); Xs = (X - Xs_mu) / Xs_sd
def ridge_fit(Xa, ya, lam, start=None):
    mm = OLogit(Xa, ya)
    def f(p):
        v, gr, _ = mm.nll_grad(p); pen = lam * (p[2:] ** 2).sum(); gpen = np.r_[0, 0, 2 * lam * p[2:]]
        return v + pen, gr + gpen
    from scipy.optimize import minimize as mz
    r = mz(f, start if start is not None else np.r_[-1, 0, np.zeros(Xa.shape[1])], jac=True, method='BFGS')
    return mm, r.x
def cv_logscore(lam):
    tot = 0
    for rep in range(5):
        rr_ = np.random.default_rng(500 + rep); folds = np.array_split(rr_.permutation(G), 5)
        for f in folds:
            te = np.isin(g, f); mm, p_ = ridge_fit(Xs[~te], y[~te], lam)
            P = mm.probs(p_, Xs[te]); tot += np.log(P[np.arange(te.sum()), y[te]]).sum()
    return tot / 5
lams = [0, 0.5, 1, 2, 4, 8, 16, 32]
cvs = [cv_logscore(l) for l in lams]
best = lams[int(np.argmax(cvs))]
print('ridge CV log score', dict(zip(lams, [round(c, 2) for c in cvs])), 'best', best)
mm, pr_ = ridge_fit(Xs, y, best)
ridge_or = np.exp(pr_[2:] / Xs_sd)
R['ridge'] = dict(lams=lams, cv=cvs, best=best, OR={v: float(ridge_or[j]) for j, v in enumerate(M4)})
for j, v in enumerate(M4): print(f"ridge {v:10s} {ridge_or[j]:.2f} (ML {np.exp(b[j]):.2f})")
# uniform shrinkage factor estimate from CV: slope of calibration on linear predictor
pred_lp = np.zeros(n)
for rep in range(1):
    folds = np.array_split(np.random.default_rng(900).permutation(G), 5)
    for f in folds:
        te = np.isin(g, f); m_ = OLogit(X[~te], y[~te]); p_, _ = m_.fit(); pred_lp[te] = X[te] @ p_[2:]
mc = OLogit(pred_lp[:, None], y); pc, _ = mc.fit()
R['cv_calib_slope'] = float(pc[2]); print('CV calibration slope', pc[2])

# ------------------------------------------------------------------ descriptive checks of item wording consequences
R['n'] = n
json.dump(R, open(OUT, 'w'), indent=1, default=float)
print('saved')
