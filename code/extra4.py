import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys; sys.stdout.reconfigure(encoding='utf-8')
from core import *
a=analytic(build(arg(1, DATA),'perception_living_09_bad_road_condition'))
X=a[M4].values; y=a.y.values; m=OLogit(X,y); p,_=m.fit()
P=m.probs(p); print('Brier', ((P[:,2]-(y==2))**2).mean().round(4), 'base', ((a.y==2).mean()*(1-(a.y==2).mean())).round(4))
for v in ['housing','rentdis','evict','service','overcrowd']:
    j=M4.index(v); lo=a[v].min()
    out=[]
    for val in [lo,4,5,a[v].max()]:
        Xv=X.copy(); Xv[:,j]=val; Q=m.probs(p,Xv).mean(0); out.append((val,round(Q[2]*100,1),round(Q[0]*100,1)))
    print(v,out)
