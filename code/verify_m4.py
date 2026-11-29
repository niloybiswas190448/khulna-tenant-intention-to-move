"""Quick check: refit M4 on the de-identified data and compare with outputs/results.json."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import json
from core import *

a = analytic(build(DATA, 'perception_living_09_bad_road_condition'))
m = OLogit(a[M4].values, a.y.values); par, ll = m.fit()
aic = -2 * ll + 2 * len(par)
OR = dict(zip(M4, np.exp(par[2:])))
ref = json.load(open(os.path.join(OUTPUTS, 'results.json'), encoding='utf-8'))
refOR = {r['var']: r['OR'] for r in ref['M4']}
print(f"n = {len(a)} households, {a.ward.nunique()} wards")
print(f"M4 log-likelihood = {ll:.3f}, AIC = {aic:.1f} (results.json: {ref['M4_aic']:.1f})")
for v in M4:
    print(f"  {v:10s} OR {OR[v]:.2f}  (results.json {refOR[v]:.2f})")
ok = (len(a) == 663 and round(aic, 1) == round(ref['M4_aic'], 1)
      and all(abs(OR[v] - refOR[v]) < 1e-4 for v in M4))
print('REPRODUCED' if ok else 'MISMATCH'); sys.exit(0 if ok else 1)
