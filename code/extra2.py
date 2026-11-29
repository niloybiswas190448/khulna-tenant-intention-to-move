import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys; sys.stdout.reconfigure(encoding='utf-8')
from core import *; from infer import *
a=analytic(build(arg(1, DATA),'perception_living_09_bad_road_condition'))
a['dw']=a[['drain_p','waste_p']].mean(axis=1)
cols=[c for c in M4 if c!='service']+['road_p','dw']
m=OLogit(a[cols].values,a.y.values); sb=ScoreBoot(m,a.ward.values); V=cluster_vcov(m,sb.full,a.ward.values); se=np.sqrt(np.diag(V))[2:]
for v in ['road_p','dw','housing','overcrowd']:
    j=cols.index(v); p,_=sb.pvalue(j); lo,hi=sb.ci(j,se=se[j]); print(v, round(np.exp(sb.full[2+j]),2), round(np.exp(lo),2), round(np.exp(hi),2), 'p',round(p,3))
print('corr road_p with drain', np.corrcoef(a.road_p,a.drain_p)[0,1].round(2), 'waste', np.corrcoef(a.road_p,a.waste_p)[0,1].round(2))
