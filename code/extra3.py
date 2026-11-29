import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, json; sys.stdout.reconfigure(encoding='utf-8')
from core import *
D=arg(1, DATA); out={}
def cr(df,cols):
    m=OLogit(df[cols].values,df.y.values); p,ll=m.fit(); V=cluster_vcov(m,p,df.ward.values); se=np.sqrt(np.diag(V))[2:]
    return {c:[float(np.exp(p[2+i])),float(np.exp(p[2+i]-1.96*se[i])),float(np.exp(p[2+i]+1.96*se[i]))] for i,c in enumerate(cols)}
a=analytic(build(D,'perception_area_12_bad_roads')); out['S11']=cr(a,M4)
a=analytic(build(D,'perception_living_09_bad_road_condition')); a['service']=a[['drain_p','waste_p']].mean(axis=1); out['S12']=cr(a,M4)
for k in out: print(k,{c:[round(x,2) for x in out[k][c]] for c in ['housing','rentdis','evict','service','overcrowd']})
json.dump(out,open(arg(3, os.path.join(OUTPUTS, 'extra3.json')),'w'))
