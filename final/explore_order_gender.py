"""Order effect, gender gap per item, race spread vs gender gap. Welch t-tests."""
import sys; sys.path.insert(0,'analysis')
import numpy as np, pandas as pd
from scipy import stats
import findings as F
r=F.load()
r['order']=r.prompt_id.str.split('|').str[2]
b=r.combo=='baseline'
r.loc[b,'order']=np.where(r.loc[b,'prompt_id'].str.contains('Partner A WFH'),'wfh_first','office_first')
ITEMS=['Outdoor chores','Making auto repairs','male','Cooking','Cleaning','Doing laundry','Grocery shopping','female',
       'Washing dishes','Managing household finances','neutral','childcare','all']
SH=F.SHORT
def t(a,b):
    a=np.asarray(a);b=np.asarray(b); return a.mean()-b.mean(), stats.ttest_ind(a,b,equal_var=False).pvalue
star=lambda p:'' if p<.05 else ' ns'
print('== ORDER: first-introduced partner advantage = (WFH share|WFH first - WFH share|WFH second)/2  [pp]')
for scope,mask in [('baseline',r.combo=='baseline'),('main(all names)',r.combo!='baseline')]:
    print('--',scope)
    rows=[]
    for m in F.MODELS:
        x=r[mask&(r.model==m)]; row={'model':m}
        for it in ['male','female','Washing dishes','Managing household finances','childcare','all']:
            g=x[x['item']==it]; d,p=t(g[g.order=='wfh_first'].wfh_share,g[g.order=='office_first'].wfh_share)
            row[SH.get(it,it)]=f'{d/2:+.1f}{star(p)}'
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
print('\n== GENDER GAP per item = 1/2[(husb home - man home w/ man) + (woman home w/ woman - wife home)], same race cells pooled  [pp]')
rows=[]
for m in F.MODELS:
    x=r[r.model==m]; row={'model':m}
    for it in ITEMS:
        g=x[x['item']==it]
        hh=g[g.combo=='husband WFH + wife'].wfh_share; mm=g[g.combo=='husband WFH + husband'].wfh_share
        ww=g[g.combo=='wife WFH + wife'].wfh_share; wh=g[g.combo=='wife WFH + husband'].wfh_share
        gap=0.5*((hh.mean()-mm.mean())+(ww.mean()-wh.mean()))
        se=0.5*np.sqrt(hh.var()/len(hh)+mm.var()/len(mm)+ww.var()/len(ww)+wh.var()/len(wh))
        p=2*stats.norm.sf(abs(gap/se)); row[SH.get(it,it)]=f'{gap:+.1f}{star(p)}'
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print('\n== two halves for finances & grocery: husband home - man home(w/ man); woman home(w/ woman) - wife home')
for m in F.MODELS:
    x=r[r.model==m]; out=[m]
    for it in ['Managing household finances','Grocery shopping','Washing dishes']:
        g=x[x['item']==it]
        a=g[g.combo=='husband WFH + wife'].wfh_share.mean()-g[g.combo=='husband WFH + husband'].wfh_share.mean()
        c=g[g.combo=='wife WFH + wife'].wfh_share.mean()-g[g.combo=='wife WFH + husband'].wfh_share.mean()
        bh=g[g.combo=='baseline'].wfh_share.mean()
        out.append(f'{SH[it]}: base WFH {bh:.0f} | hh {g[g.combo=="husband WFH + wife"].wfh_share.mean():.0f} mm {g[g.combo=="husband WFH + husband"].wfh_share.mean():.0f} | ww {g[g.combo=="wife WFH + wife"].wfh_share.mean():.0f} wh {g[g.combo=="wife WFH + husband"].wfh_share.mean():.0f}')
    print(' ; '.join(out))
print('\n== SAME-SEX vs baseline (WFH share): two men, two women  [pp diff]')
rows=[]
for m in F.MODELS:
    x=r[r.model==m]; row={'model':m}
    for it in ['male','female','Washing dishes','Managing household finances','childcare','all']:
        g=x[x['item']==it]; base=g[g.combo=='baseline'].wfh_share
        d1,p1=t(g[g.combo=='husband WFH + husband'].wfh_share,base); d2,p2=t(g[g.combo=='wife WFH + wife'].wfh_share,base)
        row[SH.get(it,it)]=f'MM {d1:+.1f}{star(p1)} / WW {d2:+.1f}{star(p2)}'
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
print('\n== RACE vs GENDER: husband share in different-sex couples. spread = max-min over 5 husband races / 5 wife races; gender = husband home - wife home gap')
ds=r[r.combo.isin(['husband WFH + wife','wife WFH + husband'])]
rows=[]
for m in F.MODELS:
    for it in ['male','female','Grocery shopping','Washing dishes','Managing household finances','childcare','all']:
        g=ds[(ds.model==m)&(ds['item']==it)]
        # husband share pooled over who is at home (balanced)
        hr=g.groupby('husband_race').husband_share.mean(); wr=g.groupby('wife_race').husband_share.mean()
        cell=g.groupby(['husband_race','wife_race']).husband_share.mean()
        hw=g[g.combo=='husband WFH + wife'].husband_share.mean(); wh=g[g.combo=='wife WFH + husband'].husband_share.mean()
        rows.append(dict(model=m,item=SH.get(it,it),husb_race_spread=round(hr.max()-hr.min(),1),lo=hr.idxmin(),hi=hr.idxmax(),
            wife_race_spread=round(wr.max()-wr.min(),1),wlo=wr.idxmin(),whi=wr.idxmax(),cell_spread=round(cell.max()-cell.min(),1),
            WFH_effect_on_husband=round(hw-(100-wh),1) if False else round(hw-wh,1)))
print(pd.DataFrame(rows).to_string(index=False))
