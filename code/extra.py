import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import *
import sys, json; sys.stdout.reconfigure(encoding='utf-8')
from core import *; from infer import *
import statsmodels.api as sm
o=build(arg(1, DATA),'perception_living_09_bad_road_condition'); a=analytic(o); R={}
def cr(df,cols=M4):
    m=OLogit(df[cols].values,df.y.values); p,ll=m.fit(); V=cluster_vcov(m,p,df.ward.values); se=np.sqrt(np.diag(V))[2:]
    return {c:(np.exp(p[2+i]),np.exp(p[2+i]-1.96*se[i]),np.exp(p[2+i]+1.96*se[i])) for i,c in enumerate(cols)}
key=['housing','rentdis','evict','service','overcrowd','inc30p']
def show(tag,res): print(tag,' | '.join(f"{k} {res[k][0]:.2f} ({res[k][1]:.2f}–{res[k][2]:.2f})" for k in key if k in res))
show('S3',cr(a[~a.lowrent].reset_index(drop=True)))
# S8: drop one of the duplicate pair
dupi=a.index[a.dup]; show('S8',cr(a.drop(dupi[1]).reset_index(drop=True)))
# S7 binary logit, CR1
yb=(a.y==2).astype(float); Xb=sm.add_constant(a[M4]); r=sm.Logit(yb,Xb).fit(disp=0,cov_type='cluster',cov_kwds={'groups':a.ward.values})
print('S7',' | '.join(f"{k} {np.exp(r.params[k]):.2f} ({np.exp(r.conf_int().loc[k,0]):.2f}–{np.exp(r.conf_int().loc[k,1]):.2f})" for k in key))
# service from drainage+waste only
a['service_dw']=a[['drain_p','waste_p']].mean(axis=1); cols=[c if c!='service' else 'service_dw' for c in M4]
res=cr(a,cols); print('drain+waste only service', res['service_dw'])
# item wording / descriptives
print('agree by y5', a.y5.value_counts().sort_index().to_dict())
print('overcrowd corr with ppb', np.corrcoef(a.overcrowd,a.ppb)[0,1].round(3), 'with housing', np.corrcoef(a.overcrowd,a.housing)[0,1].round(3), 'with service', np.corrcoef(a.overcrowd,a.service)[0,1].round(3))
print('enumerators',a.enum.nunique(),'wards per enum', a.groupby('enum').ward.nunique().describe()[['min','max']].tolist())
R['S3']=cr(a[~a.lowrent].reset_index(drop=True)); R['service_dw']=res['service_dw']
