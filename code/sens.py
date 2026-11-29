"""Remaining sensitivity analyses: S1 random intercept (Gauss-Hermite), S4, S5/S5b, S9, S10 partial PO, ward removal."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, json
sys.stdout.reconfigure(encoding='utf-8')
from core import *
from infer import jackknife
from scipy.optimize import minimize
from scipy.special import expit
DATA = arg(1, DATA); OUT = arg(3, os.path.join(OUTPUTS, 'sens.json'))
a = analytic(build(DATA, 'perception_living_09_bad_road_condition'))
KEY = ['housing', 'rentdis', 'evict', 'service', 'overcrowd', 'inc30p', 'lrent', 'deed', 'monsoon', 'econ', 'ppb']
R = {}

def cr(df, cols):
    m = OLogit(df[cols].values, df.y.values); p, ll = m.fit(); V = cluster_vcov(m, p, df.ward.values); se = np.sqrt(np.diag(V))[2:]
    return {c: [float(np.exp(p[2 + i])), float(np.exp(p[2 + i] - 1.96 * se[i])), float(np.exp(p[2 + i] + 1.96 * se[i]))] for i, c in enumerate(cols)}, ll, len(p), len(df)

def show(tag, res):
    r = res[0]; print(f'{tag} n={res[3]}', ' | '.join(f"{k} {r[k][0]:.2f} ({r[k][1]:.2f}–{r[k][2]:.2f})" for k in KEY if k in r))

# ---------- S4 floor area
s4 = a[a.floor_area > 0].copy()
for tag, f in [('S4 per100', s4.floor_area / 100), ('S4 log2', np.log2(s4.floor_area)), ('S4 log2c', np.log2(s4.floor_area) - np.log2(s4.floor_area).mean())]:
    s4['fa'] = f; res = cr(s4.reset_index(drop=True), M4 + ['fa']); show(tag, res)
s4['fa'] = np.log2(s4.floor_area); R['S4'] = cr(s4.reset_index(drop=True), M4 + ['fa'])[0]

# ---------- S5 / S5b rent gap
a['gap'] = (a.rent - a.desired_rent) / a.rent
c5 = [c if c != 'rentdis' else 'gap' for c in M4]
res = cr(a, c5); show('S5', res); R['S5'] = res[0]
a['gapc'] = a.gap.clip(-1, 1); c5b = [c if c != 'rentdis' else 'gapc' for c in M4]
res = cr(a, c5b); show('S5b', res); R['S5b'] = res[0]; print('  gap OR', [round(x, 2) for x in res[0]['gapc']])

# ---------- S9 extended controls (try codings)
s9 = a[a.profession != 'Not Applicable'].copy()
AGE = {'21-30 yrs': 2, '31-40 yrs': 3, '41-50 yrs': 4, '51-60 yrs': 5, '60+ yrs': 6}
BA = {'Less than 5 years': 1, '6-10 years': 2, '11-15 years': 3, '16-20 years': 4, 'More than 20 years': 5}
s9['age'] = s9.age_head.map(AGE)
s9['tin'] = (s9.roof != 'Concrete / Brick').astype(float)
profs = ['Non-government / Semi-government Employee', 'Government Employee', 'Day Labour / Seasonal Employee', 'Informal / Small Business']
for i, pf in enumerate(profs): s9[f'pr{i}'] = (s9.profession == pf).astype(float)
s9['bage'] = s9.bldg_age.map(BA); s9['bdk'] = (s9.bldg_age == "Don't Know").astype(float); s9['bage'] = s9.bage.fillna(s9.bage.mean())
specA = M4 + ['age', 'tin', 'pr0', 'pr1', 'pr2', 'pr3', 'bage', 'bdk']   # 23
specB = M4 + ['age', 'tin', 'pr0', 'pr1', 'pr2', 'pr3']                    # 21 (no building age)
s9['infprof'] = s9.profession.isin(['Day Labour / Seasonal Employee', 'Informal / Small Business']).astype(float)
specC = M4 + ['age', 'tin', 'infprof', 'bage', 'bdk', 'pr1']               # 21
for tag, sp in [('S9 A(23)', specA), ('S9 B(21)', specB), ('S9 C(21)', specC)]:
    show(tag, cr(s9.reset_index(drop=True), sp))
R['S9'] = cr(s9.reset_index(drop=True), specA)[0]

# ---------- S10 partial proportional odds (distance relaxed)
class PPO:
    def __init__(self, X, z, y): self.X, self.z, self.y = X, z, y
    def nll(self, par):
        t1, t2 = par[0], par[0] + np.exp(par[1]); b = par[2:2 + self.X.shape[1]]; g1, g2 = par[-2], par[-1]
        eta = self.X @ b
        F1 = expit(t1 - eta - self.z * g1); F2 = expit(t2 - eta - self.z * g2)
        p = np.choose(self.y, [F1, F2 - F1, 1 - F2])
        return -np.log(np.clip(p, 1e-300, None)).sum()
cols = [c for c in M4 if c != 'distance']
pp = PPO(a[cols].values, a.distance.values, a.y.values)
m0 = OLogit(a[M4].values, a.y.values); p0, _ = m0.fit()
start = np.r_[p0[:2], [p0[2 + M4.index(c)] for c in cols], p0[2 + M4.index('distance')], p0[2 + M4.index('distance')]]
r = minimize(pp.nll, start, method='BFGS', options={'gtol': 1e-7, 'maxiter': 20000})
k = len(r.x); ll = -r.fun
print('S10 AIC', round(2 * r.fun + 2 * k, 1), 'BIC', round(2 * r.fun + k * np.log(len(a)), 1), 'distance ORs', np.exp(r.x[-2:]).round(2))
# monotonicity check
b = r.x[2:2 + len(cols)]; eta = a[cols].values @ b
F1 = expit(r.x[0] - eta - a.distance.values * r.x[-2]); F2 = expit(r.x[0] + np.exp(r.x[1]) - eta - a.distance.values * r.x[-1])
print('  non-monotone', int((F2 < F1).sum()))
R['S10'] = {c: float(np.exp(b[i])) for i, c in enumerate(cols)}; R['S10_fit'] = [2 * r.fun + 2 * k, 2 * r.fun + k * np.log(len(a))]
print('  S10 ORs', {c: round(R['S10'][c], 2) for c in KEY if c in R['S10']})

# ---------- S1 random intercept ordinal (non-adaptive Gauss-Hermite, 40 nodes)
X = a[M4].values; y = a.y.values; g = a.ward.values; G = np.unique(g); idx = [np.where(g == c)[0] for c in G]
xn, wn = np.polynomial.hermite.hermgauss(40); nodes = np.sqrt(2) * xn; wts = wn / np.sqrt(np.pi)
def nll_ri(par):
    t1, t2 = par[0], par[0] + np.exp(par[1]); b = par[2:-1]; s = np.exp(par[-1])
    eta = (X @ b)[:, None] + s * nodes[None, :]
    F1 = expit(t1 - eta); F2 = expit(t2 - eta)
    P = np.where(y[:, None] == 0, F1, np.where(y[:, None] == 1, F2 - F1, 1 - F2))
    lp = np.log(np.clip(P, 1e-300, None))
    tot = 0.0
    for ix in idx:
        L = lp[ix].sum(0); mx = L.max(); tot += mx + np.log((wts * np.exp(L - mx)).sum())
    return -tot
r1 = minimize(nll_ri, np.r_[p0, 0.0], method='BFGS', options={'gtol': 1e-6, 'maxiter': 20000})
s2 = np.exp(2 * r1.x[-1]); icc = s2 / (s2 + np.pi ** 2 / 3); mor = np.exp(np.sqrt(2 * s2) * 0.6745)
from scipy.optimize import approx_fprime
# numerical Hessian for SEs
def hess(f, x, e=1e-4):
    n = len(x); H = np.zeros((n, n))
    for i in range(n):
        d = np.zeros(n); d[i] = e
        H[:, i] = (approx_fprime(x + d, f, 1e-5) - approx_fprime(x - d, f, 1e-5)) / (2 * e)
    return (H + H.T) / 2
H = hess(nll_ri, r1.x); V = np.linalg.inv(H); se = np.sqrt(np.diag(V))
bri = r1.x[2:-1]; seb = se[2:-1]
R['S1'] = {c: [float(np.exp(bri[i])), float(np.exp(bri[i] - 1.96 * seb[i])), float(np.exp(bri[i] + 1.96 * seb[i]))] for i, c in enumerate(M4)}
llr = -r1.fun; ll0 = OLogit(X, y).fit()[1]
from scipy.stats import chi2
lrt = 2 * (llr - ll0); p_lrt = 0.5 * chi2.sf(lrt, 1)
R['S1_var'] = dict(sigma2=float(s2), icc=float(icc), mor=float(mor), lrt=float(lrt), p=float(p_lrt))
print(f'S1 sigma2 {s2:.2f} ICC {icc:.2f} MOR {mor:.2f} LRT {lrt:.1f} p {p_lrt:.2g}')
print('  S1', ' | '.join(f"{k} {R['S1'][k][0]:.2f} ({R['S1'][k][1]:.2f}–{R['S1'][k][2]:.2f})" for k in KEY))
print('  max |Δlog-odds| vs M4', np.abs(bri - p0[2:]).max().round(2))

# ---------- ward removal ranges
est, _ = jackknife(X, y, g, start=p0)
R['ward_range'] = {c: [float(np.exp(est[:, i].min())), float(np.exp(est[:, i].max()))] for i, c in enumerate(M4)}
print('ward range', {k: [round(v, 2) for v in R['ward_range'][k]] for k in KEY})
R['jk_est'] = est.tolist()
json.dump(R, open(OUT, 'w'), indent=1)
print('saved')
