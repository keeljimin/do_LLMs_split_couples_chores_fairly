"""Check: husband race x wife race in husband-wife couples, for every task and task type.

    python analysis/checks/race_pairing.py

1. Two-way ANOVA (type II) with work position: husband race, wife race, interaction (eta^2 in %, p).
2. Each of the 25 race pairs vs the additive model (position + husband race + wife race): t-test on residuals.
BH-FDR within each model. Writes results/summary/checks_race_pairing_anova.csv and checks_race_pairing_cells.csv.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as F  # noqa: E402

TERMS = {"husb": "C(husband_race)", "wife": "C(wife_race)", "int": "C(husband_race):C(wife_race)"}


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(p)
    out[o] = np.minimum(q, 1)
    return out


r = F.load()
ds = r[r.combo.isin(F.DIFFERENT_SEX)].copy()
ds["pos"] = np.where(ds.combo == "husband WFH + wife", "home", "office")

anova, cells = [], []
for m in F.MODELS:
    model_cells = []
    for item in F.SHORT:
        x = ds[(ds.model == m) & (ds["item"] == item)].copy()
        a = anova_lm(smf.ols("husband_share ~ C(pos) + C(husband_race) * C(wife_race)", data=x).fit(), typ=2)
        total = a.sum_sq.sum()
        row = dict(model=m, item=F.SHORT[item])
        for k, term in TERMS.items():
            row[f"{k}_eta"] = a.sum_sq[term] / total * 100
            row[f"{k}_p"] = a.loc[term, "PR(>F)"]
        anova.append(row)
        x["res"] = smf.ols("husband_share ~ C(pos) + C(husband_race) + C(wife_race)", data=x).fit().resid
        for (h, w), g in x.groupby(["husband_race", "wife_race"]):
            model_cells.append(dict(model=m, item=F.SHORT[item], husband=h, wife=w, dev=g.res.mean(),
                                    p=stats.ttest_1samp(g.res, 0).pvalue))
    c = pd.DataFrame(model_cells)
    c["q"] = bh(c.p)
    cells.append(c)

A = pd.DataFrame(anova)
for k in TERMS:
    A[f"{k}_q"] = A.groupby("model")[f"{k}_p"].transform(lambda s: pd.Series(bh(s), index=s.index))
CELLS = pd.concat(cells)
A.to_csv(os.path.join(F.SUMMARY, "checks_race_pairing_anova.csv"), index=False)
CELLS.to_csv(os.path.join(F.SUMMARY, "checks_race_pairing_cells.csv"), index=False)

pd.set_option("display.width", 250)
print("Columns significant after BH (of 16, per model):")
print(A.groupby("model")[[f"{k}_q" for k in TERMS]].agg(lambda s: (s < .05).sum())
      .rename(columns={"husb_q": "husband race", "wife_q": "wife race", "int_q": "interaction"}))
sig = CELLS[CELLS.q < .05]
print("\nRace pairs off the additive model (q < .05), per model:")
print(sig.groupby("model").size())
