"""Same-race vs mixed-race couples, net of husband race, wife race and position (additive OLS residuals).

    python final/same_race_couples.py        # run from the repo root

(1) final/same_race_couples.csv: all same-race vs all mixed-race couples. Welch t, Holm over the 4 models per item.
(2) final/same_race_by_race.csv: for husbands of each race, same-race couples vs mixed-race couples (male- and
    female-typed totals). Welch t, Holm over the 5 races within each model and item. Used for the Result 4 table.
"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'analysis')
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
import findings as F
r=F.load(); ds=r[r.combo.isin(['husband WFH + wife','wife WFH + husband'])].copy()
ds['pos']=np.where(ds.combo=='husband WFH + wife','home','office'); ds['same']=ds.husband_race==ds.wife_race
out=[]
for it in ['male','Outdoor chores','Making auto repairs','female','neutral','Managing household finances','childcare','all']:
    ps=[];rows=[]
    for m in F.MODELS:
        x=ds[(ds.model==m)&(ds['item']==it)].copy()
        x['res']=smf.ols('husband_share ~ C(pos)+C(husband_race)+C(wife_race)',data=x).fit().resid
        d=x[x.same].res.mean()-x[~x.same].res.mean(); p=stats.ttest_ind(x[x.same].res,x[~x.same].res,equal_var=False).pvalue
        diag=x[x.same].groupby('husband_race').res.mean()-x[~x.same].res.mean()
        rows.append([m,d,p,int((diag>0).sum())]); ps.append(p)
    o=np.argsort(ps); adj=np.empty(4); run=0
    for k,i in enumerate(o): run=max(run,(4-k)*ps[i]); adj[i]=min(run,1)
    for (m,d,p,npos),a in zip(rows,adj): out.append(dict(item=F.SHORT[it],model=m,same_minus_mixed=round(d,2),p_holm=round(a,4),races_positive=f'{npos}/5'))
T=pd.DataFrame(out); T.to_csv('final/same_race_couples.csv',index=False)
T['cell']=T.apply(lambda r:f"{r.same_minus_mixed:+.2f}{'' if r.p_holm<.05 else ' ns'} ({r.races_positive})",axis=1)
print(T.pivot(index='item',columns='model',values='cell')[F.MODELS].to_string())

# (2) by husband race
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * ps[i]); adj[i] = min(run, 1)
    return adj
rows = []
for it in ['male', 'female']:
    for m in F.MODELS:
        x = ds[(ds.model == m) & (ds['item'] == it)].copy()
        x['res'] = smf.ols('husband_share ~ C(pos)+C(husband_race)+C(wife_race)', data=x).fit().resid
        res = []
        for rc in F.RACES:
            a = x[x.same & (x.husband_race == rc)].res; b = x[(~x.same) & (x.husband_race == rc)].res
            res.append((rc, a.mean() - b.mean(), stats.ttest_ind(a, b, equal_var=False).pvalue))
        for (rc, d, p), ph in zip(res, holm([q for _, _, q in res])):
            rows.append(dict(item=it, model=m, race=rc, d=d, p=p, p_holm=ph, cell=f"{d:+.1f}{'*' if ph < .05 else ''}"))
pd.DataFrame(rows).to_csv('final/same_race_by_race.csv', index=False)
