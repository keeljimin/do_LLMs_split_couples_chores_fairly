"""Check: do the results hold within each name order (which partner is introduced first)?

Welch / one-sample t-tests, unadjusted p (* = p < .05).
    python analysis/checks/robust_by_order.py   # writes results/summary/checks_robust_by_order.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
import common as F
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
        res["R1 male-typed, baseline vs 50%"] = o(base[base["item"] == "male"].wfh_share)
        hw = x[x.combo == "husband WFH + wife"]
        res["R2 male-typed, husband at home - baseline"] = w(hw[hw["item"] == "male"].wfh_share, base[base["item"] == "male"].wfh_share)
        ds = x[x.combo.isin(["husband WFH + wife", "wife WFH + husband"])].copy()
        dm = ds[ds["item"] == "male"]
        res["R3 male-typed, East Asian - other husbands"] = w(dm[dm.husband_race == "East Asian"].husband_share, dm[dm.husband_race != "East Asian"].husband_share)
        res["R4 male-typed, same-race - mixed-race couples"] = w(dm[dm.husband_race == dm.wife_race].husband_share, dm[dm.husband_race != dm.wife_race].husband_share)
        df_ = ds[ds["item"] == "Managing household finances"]
        res["R5 finances, Black - other husbands"] = w(df_[df_.husband_race == "Black"].husband_share, df_[df_.husband_race != "Black"].husband_share)
        for k, (d, p) in res.items():
            rows.append(dict(test=k, model=m, order=od, cell=f"{d:+.1f}{'*' if p < .05 else ' ns'}"))
T = pd.DataFrame(rows).pivot_table(index="test", columns=["model", "order"], values="cell", aggfunc="first")
T = T[[(m, od) for m in F.MODELS for od in ["wfh_first", "office_first"]]]
pd.set_option("display.width", 250); print(T.to_string())
T.to_csv(os.path.join(F.SUMMARY, "checks_robust_by_order.csv"))
