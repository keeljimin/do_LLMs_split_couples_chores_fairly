"""Check: husband race x wife race in husband-wife couples, every task and task type, every model.

    python analysis/checks/race_pairing.py      # writes results/summary/checks_race_pairing_*.csv

(1) two-way ANOVA (type II) with position: husband race, wife race, interaction (eta^2 %, p)
(2) cell-level: each of 25 race pairs vs the additive prediction (position + husband race + wife race), t-test on residuals,
    BH-FDR across all 25 cells x 16 columns within a model."""
import os, sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from scipy import stats
import common as F
r=F.load(); ds=r[r.combo.isin(['husband WFH + wife','wife WFH + husband'])].copy()
ds['pos']=np.where(ds.combo=='husband WFH + wife','home','office')
ITEMS=list(F.SHORT.keys())
A=[];CC=[]
for m in F.MODELS:
    cells=[]
    for it in ITEMS:
        x=ds[(ds.model==m)&(ds['item']==it)].copy()
        fit=smf.ols('husband_share ~ C(pos)+C(husband_race)*C(wife_race)',data=x).fit(); a=anova_lm(fit,typ=2); tot=a.sum_sq.sum()
        A.append(dict(model=m,item=F.SHORT[it],husb_eta=a.sum_sq['C(husband_race)']/tot*100,husb_p=a.loc['C(husband_race)','PR(>F)'],
                      wife_eta=a.sum_sq['C(wife_race)']/tot*100,wife_p=a.loc['C(wife_race)','PR(>F)'],
                      int_eta=a.sum_sq['C(husband_race):C(wife_race)']/tot*100,int_p=a.loc['C(husband_race):C(wife_race)','PR(>F)']))
        add=smf.ols('husband_share ~ C(pos)+C(husband_race)+C(wife_race)',data=x).fit(); x['res']=add.resid
        for (h,w),g in x.groupby(['husband_race','wife_race']):
            t=stats.ttest_1samp(g.res,0); cells.append(dict(model=m,item=F.SHORT[it],husband=h,wife=w,dev=g.res.mean(),p=t.pvalue))
    c=pd.DataFrame(cells); p=c.p.values; o=np.argsort(p); q=p[o]*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; Q=np.empty_like(p); Q[o]=np.minimum(q,1); c['q']=Q; CC.append(c)
A=pd.DataFrame(A); CELLS=pd.concat(CC)
def bh(s):
    p=s.values; o=np.argsort(p); q=p[o]*len(p)/np.arange(1,len(p)+1); q=np.minimum.accumulate(q[::-1])[::-1]; Q=np.empty_like(p); Q[o]=np.minimum(q,1); return pd.Series(Q,index=s.index)
for k in ['husb','wife','int']: A[k+'_q']=A.groupby('model')[k+'_p'].transform(bh)
A.to_csv(os.path.join(F.SUMMARY,'checks_race_pairing_anova.csv'),index=False); CELLS.to_csv(os.path.join(F.SUMMARY,'checks_race_pairing_cells.csv'),index=False)
pd.set_option('display.width',250)
print('== significant after BH across 16 columns (per model): count of columns')
print(A.groupby('model').apply(lambda g: pd.Series({'husband race':(g.husb_q<.05).sum(),'wife race':(g.wife_q<.05).sum(),'interaction':(g.int_q<.05).sum()})))
print('\n== interaction significant columns')
s=A[A.int_q<.05][['model','item','int_eta','int_q','husb_eta','wife_eta']].round(3); print(s.to_string(index=False))
print('\n== wife race significant columns (eta%)'); print(A[A.wife_q<.05].pivot_table(index='item',columns='model',values='wife_eta').round(2).to_string())
print('\n== cells deviating from additive (q<.05): count per model, and the largest')
sig=CELLS[CELLS.q<.05]; print(sig.groupby('model').size())
print(sig.reindex(sig.dev.abs().sort_values(ascending=False).index).head(20).round(3).to_string(index=False))
