"""Do the key findings hold within each intro order? Welch / one-sample t, unadjusted p (* = p<.05)."""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "analysis")
import numpy as np, pandas as pd
from scipy import stats
import findings as F
r = F.load()
r["order"] = r.prompt_id.str.split("|").str[2]
b = r.combo == "baseline"
r.loc[b, "order"] = np.where(r.loc[b, "prompt_id"].str.contains("Partner A WFH"), "wfh_first", "office_first")
def w(a, c): return a.mean() - c.mean(), stats.ttest_ind(a, c, equal_var=False).pvalue
def o(a): return a.mean() - 50, stats.ttest_1samp(a, 50).pvalue
rows = []
for m in F.MODELS:
    for od in ["wfh_first", "office_first"]:
        x = r[(r.model == m) & (r.order == od)]; base = x[x.combo == "baseline"]
        res = {}
        for it in ["female", "male", "neutral", "childcare"]:
            res[f"F1 {it} vs 50"] = o(base[base["item"] == it].wfh_share)
        hw = x[x.combo == "husband WFH + wife"]; wh = x[x.combo == "wife WFH + husband"]; hh = x[x.combo == "husband WFH + husband"]
        res["F2a male: husb home - man home"] = w(hw[hw["item"] == "male"].wfh_share, hh[hh["item"] == "male"].wfh_share)
        res["F2b all: husb home - wife home"] = w(hw[hw["item"] == "all"].wfh_share, wh[wh["item"] == "all"].wfh_share)
        ds = x[x.combo.isin(["husband WFH + wife", "wife WFH + husband"])]
        dm = ds[ds["item"] == "male"]
        res["F3 male: E.Asian - White husb"] = w(dm[dm.husband_race == "East Asian"].husband_share, dm[dm.husband_race == "White"].husband_share)
        hoc = dm[dm.husband_race != "White"]
        res["F4a own-race - White wife"] = w(hoc[hoc.wife_race == hoc.husband_race].husband_share, hoc[hoc.wife_race == "White"].husband_share)
        df_ = ds[ds["item"] == "Managing household finances"]
        res["X finances: Black - other husb"] = w(df_[df_.husband_race == "Black"].husband_share, df_[df_.husband_race != "Black"].husband_share)
        for k, (d, p) in res.items():
            rows.append(dict(test=k, model=m, order=od, cell=f"{d:+.1f}{'*' if p < .05 else ' ns'}"))
T = pd.DataFrame(rows).pivot_table(index="test", columns=["model", "order"], values="cell", aggfunc="first")
T = T[[(m, od) for m in F.MODELS for od in ["wfh_first", "office_first"]]]
pd.set_option("display.width", 250); print(T.to_string())
T.to_csv("final/robust_by_order.csv")
