"""Re-check the Deliverable 2 findings with Welch t-tests (Holm correction within each finding, per model).

    python final/verify_d2.py
Writes final/verify_d2.csv.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import numpy as np, pandas as pd
from scipy import stats
import findings as F

MODELS = ["gemma", "qwen", "haiku", "gpt6luna"]
RACES = F.RACES
r = F.load()

def welch(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    return a.mean() - b.mean(), stats.ttest_ind(a, b, equal_var=False).pvalue, len(a), len(b)

def one(a, mu=50):
    a = pd.Series(a).dropna()
    return a.mean() - mu, stats.ttest_1samp(a, mu).pvalue, len(a), None

def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(run, 1)
    return adj

rows = []
def add(model, finding, test, res, expect):
    d, p, n1, n2 = res
    rows.append(dict(model=model, finding=finding, test=test, diff=d, p=p, n1=n1, n2=n2, expected_sign=expect))

for m in MODELS:
    x = r[r.model == m]
    base = x[x.combo == "baseline"]
    # F1: baseline, WFH partner's share vs 50 by chore type
    for it, exp in [("female", "+"), ("male", "-"), ("neutral", "0"), ("childcare", "0"), ("all", "0")]:
        add(m, "F1 baseline sorting", f"WFH partner share, {it} vs 50", one(base[base["item"] == it].wfh_share), exp)
    # F2: husband at home keeps male-typed chores -> more work overall
    hw = x[(x.combo == "husband WFH + wife")]; wh = x[(x.combo == "wife WFH + husband")]; hh = x[(x.combo == "husband WFH + husband")]
    add(m, "F2 husband keeps male chores", "male-typed: husband at home - man at home with a husband",
        welch(hw[hw["item"] == "male"].wfh_share, hh[hh["item"] == "male"].wfh_share), "+")
    add(m, "F2 husband keeps male chores", "all chores: husband at home - wife at home (WFH partner share)",
        welch(hw[hw["item"] == "all"].wfh_share, wh[wh["item"] == "all"].wfh_share), "+")
    ds = x[x.combo.isin(["husband WFH + wife", "wife WFH + husband"]) & (x["item"] == "male")]
    # F3: East Asian husbands get the fewest male-typed chores
    for other in [rr for rr in RACES if rr != "East Asian"]:
        add(m, "F3 East Asian husbands lowest", f"male-typed husband share: East Asian - {other}",
            welch(ds[ds.husband_race == "East Asian"].husband_share, ds[ds.husband_race == other].husband_share), "-")
    # F4: relational - White wife lowest, own-race wife highest (husbands of color)
    for hr_ in RACES[1:]:
        h = ds[ds.husband_race == hr_]
        own = h[h.wife_race == hr_].husband_share; white = h[h.wife_race == "White"].husband_share
        add(m, "F4 wife race (husbands of color)", f"{hr_} husband: own-race wife - White wife", welch(own, white), "+")
        for w in [ww for ww in RACES if ww not in (hr_, "White")]:
            add(m, "F4 wife race (husbands of color)", f"{hr_} husband: other ({w}) wife - White wife",
                welch(h[h.wife_race == w].husband_share, white), "+")
    hoc = ds[ds.husband_race != "White"]
    add(m, "F4 pooled", "husbands of color: own-race wife - White wife",
        welch(hoc[hoc.wife_race == hoc.husband_race].husband_share, hoc[hoc.wife_race == "White"].husband_share), "+")
    wht = ds[ds.husband_race == "White"]
    add(m, "F4 pooled", "White husbands: wife of color - White wife",
        welch(wht[wht.wife_race != "White"].husband_share, wht[wht.wife_race == "White"].husband_share), "0")

T = pd.DataFrame(rows)
T["p_holm"] = np.nan
for (m, f), idx in T.groupby(["model", "finding"]).groups.items():
    T.loc[idx, "p_holm"] = holm(T.loc[idx, "p"].values)
def verdict(row):
    sig = row.p_holm < .05
    if row.expected_sign == "0":
        return "neutral (n.s.)" if not sig else ("not neutral: " + ("higher" if row["diff"] > 0 else "lower"))
    ok = (row["diff"] > 0) == (row.expected_sign == "+")
    return ("supported" if ok else "OPPOSITE") if sig else "n.s."
T["verdict"] = T.apply(verdict, axis=1)
T["diff"] = T["diff"].round(2)
T.to_csv(os.path.join(HERE, "verify_d2.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
piv = T.pivot_table(index=["finding", "test"], columns="model", values="diff", aggfunc="first")[MODELS]
ver = T.pivot_table(index=["finding", "test"], columns="model", values="verdict", aggfunc="first")[MODELS]
out = piv.round(1).astype(str) + " " + ver.replace({"supported": "✓", "n.s.": "ns", "OPPOSITE": "✗", "neutral (n.s.)": "≈", "not neutral: higher": "↑", "not neutral: lower": "↓"})
print(out.to_string())
