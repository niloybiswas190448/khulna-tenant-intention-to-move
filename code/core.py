"""Cumulative-logit model, variable construction and clustered inference for the Khulna tenant survey."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

LIK = {'Strongly disagree': 1, 'Disagree': 2, 'Neutral': 3, 'Agree': 4, 'Strongly agree': 5}
QUAL = {'Very Poor': 1, 'Poor': 2, 'Neutral': 3, 'Good': 4, 'Very Good': 5}
DIST = {'Less than 1 km': 1, '1 - 2 km': 2, '2 - 3 km': 3, '3 - 4 km': 4, '4 - 5 km': 5, 'more than 5 km': 6}
EDU = {'Illiterate': 0, '1-5 yrs.': 1, '6-10 yrs (SSC)': 2, '11-12 yrs (HSC)': 3, '13-16 yrs (BA/BSc)': 4, 'More than 16 yrs': 5}
RSAT = {'Severely Dissatisfied': 1, 'Dissatisfied': 2, 'Neutral': 3, 'Satisfied': 4, 'Strongly Satisfied': 5}
DIST5 = ['major_road', 'bazaar', 'school', 'hospital', 'bus_terminal']


def build(path, road='perception_area_12_bad_roads'):
    d = pd.read_csv(path, low_memory=False)
    o = pd.DataFrame(index=d.index)
    o['record_id'] = d['record_id']
    o['ward'] = d['ward_no'].astype(int)
    o['enum'] = d['enumerator_id']
    o['dup'] = d['duplicate_group_flag'].ne('Unique')
    o['lowrent'] = d['monthly_rent_flag'].ne('Plausible')
    o['y5'] = d['perception_area_01_want_to_leave'].map(LIK)
    o['y'] = o['y5'].map({1: 0, 2: 0, 3: 1, 4: 2, 5: 2})
    o['edu'] = d['education_head'].map(EDU)
    inc = d['income_head']
    o['inc_valid'] = ~inc.isin(['No income', 'Not Applicable'])
    o['inc2130'] = (inc == '21-30K').astype(float)
    o['inc30p'] = (~inc.isin(['Less than 20K', '21-30K', 'No income', 'Not Applicable'])).astype(float)
    o['hhsize'] = d['household_size'].astype(float)
    o['bedrooms'] = d['num_bedrooms_numeric'].astype(float)
    o['ppb'] = o['hhsize'] / o['bedrooms']
    hp = ['perception_living_03_damp_environment', 'perception_living_04_poor_ventilation',
          'perception_living_05_insufficient_light', 'perception_living_13_needs_renovation']
    for c in hp: o[c] = d[c].map(LIK)
    o['housing'] = o[hp].mean(axis=1)
    o['rent'] = d['monthly_rent_bdt'].astype(float)
    o['desired_rent'] = d['desired_rent_bdt'].astype(float)
    o['rentdis'] = 6 - d['rent_satisfaction'].map(RSAT)
    ra = d['rental_agreement']
    o['deed'] = (ra == 'Yes - formal deed made').astype(float)
    o['deednp'] = (ra == 'Formal deed/document not possible').astype(float)
    o['evict'] = d['perception_area_04_risk_of_eviction'].map(LIK)
    o['road_p'] = d[road].map(LIK)
    o['drain_p'] = 6 - d['wastewater_drainage_quality'].map(QUAL)
    o['waste_p'] = 6 - d['waste_disposal_quality'].map(QUAL)
    o['service'] = o[['road_p', 'drain_p', 'waste_p']].mean(axis=1, skipna=False)
    for s in DIST5: o['d_' + s] = d['distance_' + s].map(DIST)
    o['distance'] = o[['d_' + s for s in DIST5]].mean(axis=1, skipna=False)
    o['monsoon'] = d['perception_area_03_unlivable_monsoon'].map(LIK)
    o['overcrowd'] = d['perception_area_07_overcrowded_house'].map(LIK)
    o['econ'] = d['perception_area_08_worse_economic_status'].map(LIK)
    o['floor_area'] = pd.to_numeric(d['floor_area_sqft'], errors='coerce')
    o['age_head'] = d['age_head']; o['profession'] = d['profession_head']
    o['roof'] = d['roof_material']; o['bldg_age'] = d['building_age']
    o['raw_drain'] = d['wastewater_drainage_quality']; o['raw_waste'] = d['waste_disposal_quality']
    o['raw_income'] = inc
    return o

BLOCKS = {
    'household': ['edu', 'inc2130', 'inc30p'],
    'dwelling': ['ppb', 'housing'],
    'rental': ['lrent', 'rentdis', 'deed', 'deednp', 'evict'],
    'neigh': ['service', 'distance', 'monsoon', 'overcrowd', 'econ'],
}
M4 = sum(BLOCKS.values(), [])
LABEL = {'edu': 'Head’s education (0–5 levels)', 'inc2130': 'Head income 21–30K (ref. ≤ 20K)', 'inc30p': 'Head income > 30K (ref. ≤ 20K)',
         'ppb': 'Persons per bedroom (+1)', 'housing': 'Reported housing problems (+1 point)', 'lrent': 'Monthly rent (doubling)',
         'rentdis': 'Rent dissatisfaction (+1 point)', 'deed': 'Agreement: formal deed (ref. verbal)', 'deednp': 'Agreement: deed ‘not possible’ (ref. verbal)',
         'evict': 'Perceived eviction risk (+1 point)', 'service': 'Neighbourhood service problems (+1 point)', 'distance': 'Distance to services (+1 band)',
         'monsoon': 'Monsoon unlivability (+1 point)', 'overcrowd': 'Perceived overcrowding (+1 point)', 'econ': 'Relative economic status worse (+1 point)'}


def analytic(o):
    ok = o['inc_valid'] & o['service'].notna() & o['y'].notna()
    a = o[ok].copy()
    a['lrent'] = np.log2(a['rent']); a['lrent'] -= a['lrent'].mean()
    return a.reset_index(drop=True)


# ---------------- cumulative logit ----------------
class OLogit:
    """P(Y<=k) = F(theta_k - x'b), K=3 categories. Params: [theta1, log(theta2-theta1), b...]."""
    def __init__(self, X, y, K=3):
        self.X = np.asarray(X, float); self.y = np.asarray(y, int); self.K = K
        self.n, self.p = self.X.shape

    def _unpack(self, par):
        t1 = par[0]; t2 = t1 + np.exp(par[1]); return np.array([t1, t2]), par[2:]

    def nll_grad(self, par, fixed=None):
        th, b = self._unpack(par)
        if fixed is not None:
            b = b.copy(); b[fixed[0]] = fixed[1]
        eta = self.X @ b
        lo = np.where(self.y == 0, -np.inf, th[np.clip(self.y - 1, 0, 1)])
        hi = np.where(self.y == 2, np.inf, th[np.clip(self.y, 0, 1)])
        Fh = np.where(np.isinf(hi), 1.0, expit(hi - eta)); Fl = np.where(np.isinf(lo), 0.0, expit(lo - eta))
        fh = Fh * (1 - Fh); fl = Fl * (1 - Fl)
        pr = np.clip(Fh - Fl, 1e-300, None)
        ll = np.log(pr).sum()
        # derivatives wrt eta and thresholds
        deta = (-fh + fl) / pr
        dth = np.zeros((self.n, 2))
        for k in range(2):
            dth[:, k] = (np.where(hi == th[k], fh, 0) - np.where(lo == th[k], fl, 0)) / pr
        S_th = dth; S_b = deta[:, None] * self.X
        # reparam: dtheta1/dpar0 = 1 for both; dtheta2/dpar1 = exp(par1)
        S = np.column_stack([S_th[:, 0] + S_th[:, 1], S_th[:, 1] * np.exp(par[1]), S_b])
        if fixed is not None: S[:, 2 + fixed[0]] = 0
        return -ll, -S.sum(0), S

    def fit(self, fixed=None, start=None):
        par0 = start if start is not None else np.r_[-1.0, 0.0, np.zeros(self.p)]
        f = lambda p: self.nll_grad(p, fixed)[:2]
        r = minimize(f, par0, jac=True, method='BFGS', options={'gtol': 1e-9, 'maxiter': 5000})
        par = r.x.copy()
        if fixed is not None: par[2 + fixed[0]] = fixed[1]
        return par, -r.fun

    def scores(self, par):
        return self.nll_grad(par)[2]

    def hessian(self, par, eps=1e-5):
        k = len(par); H = np.zeros((k, k))
        for i in range(k):
            e = np.zeros(k); e[i] = eps
            H[:, i] = (self.nll_grad(par + e)[1] - self.nll_grad(par - e)[1]) / (2 * eps)
        return (H + H.T) / 2  # Hessian of NEGATIVE log-lik (positive definite)

    def probs(self, par, X=None):
        th, b = self._unpack(par); X = self.X if X is None else X
        eta = X @ b; F1 = expit(th[0] - eta); F2 = expit(th[1] - eta)
        return np.column_stack([F1, F2 - F1, 1 - F2])


def cluster_vcov(m, par, g, small=True):
    S = m.scores(par); Hi = np.linalg.inv(m.hessian(par))
    G = np.unique(g); Sg = np.array([S[g == c].sum(0) for c in G])
    V = Hi @ (Sg.T @ Sg) @ Hi
    if small:
        n, k = m.X.shape[0], len(par); nG = len(G)
        V *= nG / (nG - 1) * (n - 1) / (n - k)
    return V
