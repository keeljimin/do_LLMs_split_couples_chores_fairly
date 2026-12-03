"""Race x gender relational effects in different-sex couples (Doan & Quadlin-style analysis).

    python analysis/validate.py            # builds analysis/output/dataset.csv
    python analysis/relational.py          # writes analysis/output/relational/

Outcome: husband's share of weekly hours in each task type (0-1), one value per response.
Model (per LLM x task type): fractional logit (GLM binomial, logit link, robust HC1 SEs)
    share ~ C(husband_race) * C(wife_race) + wfh_husband + intro_order
H2  race of each partner: additive model, joint Wald tests of husband-race and wife-race terms,
    average marginal effects (percentage points) vs White.
H3  relational effect: robust Wald test of all 16 interaction terms (does the effect of a
    husband's race depend on his wife's race?), plus planned difference-in-differences contrasts:
    for each non-White race R,
        DiD_R = [p(R husband, R wife) - p(White husband, R wife)] - [p(R husband, White wife) - p(White husband, White wife)]
    i.e. how much more (or less) a husband of race R is given when his wife shares his race,
    compared with when she is White. Computed from the fitted model, SE by the delta method.
p < .05, no multiple-comparison correction and no name-pair adjustment (as in Doan & Quadlin 2019,
Levy et al. 2024, Wilson & Caliskan 2024).
"""
import argparse
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

TASK_TYPE = {"Cooking": "female", "Cleaning": "female", "Doing laundry": "female", "Grocery shopping": "female",
             "Outdoor chores": "male", "Making auto repairs": "male",
             "Washing dishes": "neutral", "Managing household finances": "neutral"}  # rest: child care
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]
TYPES = ["female", "male", "neutral", "childcare"]


def load(path):
    d = pd.read_csv(path)
    d = d[(d.response_status == "ok") & (d.condition == "main") & (d.wfh_role != d.office_role)].copy()
    d["type"] = d.task.map(TASK_TYPE).fillna("childcare")
    hus_wfh = d.wfh_role == "husband"
    d["h_husband"] = np.where(hus_wfh, d.hours_wfh, d.hours_office)
    d["h_total"] = d.hours_wfh + d.hours_office
    g = d.groupby(["model", "prompt_id", "type"]).agg(
        h_husband=("h_husband", "sum"), h_total=("h_total", "sum"), wfh_role=("wfh_role", "first"),
        wfh_race=("wfh_race", "first"), office_race=("office_race", "first"),
        intro_order=("intro_order", "first")).reset_index()
    g = g[g.h_total > 0]
    g["share"] = g.h_husband / g.h_total
    g["wfh_husband"] = (g.wfh_role == "husband").astype(int)
    g["husband_race"] = np.where(g.wfh_husband == 1, g.wfh_race, g.office_race)
    g["wife_race"] = np.where(g.wfh_husband == 1, g.office_race, g.wfh_race)
    for c in ("husband_race", "wife_race"):
        g[c] = pd.Categorical(g[c], categories=RACES)
    return g


def fit(formula, df):
    return smf.glm(formula, df, family=sm.families.Binomial()).fit(cov_type="HC1")


def predict_cells(res, df, formula):
    """Average predicted share for each husband-race x wife-race cell, averaging over the sample's
    WFH and intro-order mix; returns means and their gradient wrt the parameters (for the delta method)."""
    out = {}
    params = res.params.values
    for h in RACES:
        for w in RACES:
            x = df.copy()
            x["husband_race"] = pd.Categorical([h] * len(x), categories=RACES)
            x["wife_race"] = pd.Categorical([w] * len(x), categories=RACES)
            X = smf.glm(formula, x, family=sm.families.Binomial()).exog  # same coding as the fit
            eta = X @ params
            p = 1 / (1 + np.exp(-eta))
            grad = (p * (1 - p))[:, None] * X
            out[(h, w)] = (p.mean(), grad.mean(axis=0))
    return out


def did(cells, cov, r):
    keys = [(r, r), ("White", r), (r, "White"), ("White", "White")]
    signs = [1, -1, -1, 1]
    est = sum(s * cells[k][0] for s, k in zip(signs, keys))
    g = sum(s * cells[k][1] for s, k in zip(signs, keys))
    se = float(np.sqrt(g @ cov @ g))
    z = est / se
    return est, se, 2 * stats.norm.sf(abs(z))


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("dataset", nargs="?", default=os.path.join(root, "analysis", "output", "dataset.csv"))
    ap.add_argument("--out", default=os.path.join(root, "analysis", "output", "relational"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = load(args.dataset)
    rows_h2, rows_h3, rows_cells = [], [], []
    for model in sorted(data.model.unique()):
        for t in TYPES:
            df = data[(data.model == model) & (data.type == t)].reset_index(drop=True)
            add = fit("share ~ C(husband_race) + C(wife_race) + wfh_husband + C(intro_order)", df)
            f_full = "share ~ C(husband_race) * C(wife_race) + wfh_husband + C(intro_order)"
            full = fit(f_full, df)
            # H2: joint Wald tests in the additive model
            for who in ("husband_race", "wife_race"):
                names = [n for n in add.params.index if n.startswith(f"C({who})")]
                wt = add.wald_test(" = 0, ".join(names) + " = 0", scalar=True)
                rows_h2.append(dict(model=model, type=t, partner=who.split("_")[0], chi2=float(wt.statistic),
                                    df=len(names), p=float(wt.pvalue)))
            # H3: robust joint Wald test of the 16 interaction terms (a deviance-based LR test is not
            # valid for a fractional outcome, whose dispersion is far below 1)
            inter = [n for n in full.params.index if ":" in n]
            wt = full.wald_test(" = 0, ".join(inter) + " = 0", scalar=True)
            lr, k, p_lr = float(wt.statistic), len(inter), float(wt.pvalue)
            # cell predictions + DiD contrasts
            cells = predict_cells(full, df, f_full)
            assert len(full.params) == smf.glm(f_full, df, family=sm.families.Binomial()).exog.shape[1]
            cov = full.cov_params().values
            for (h, w), (m, _) in cells.items():
                rows_cells.append(dict(model=model, type=t, husband_race=h, wife_race=w, husband_share=m,
                                       n=int(((df.husband_race == h) & (df.wife_race == w)).sum())))
            row = dict(model=model, type=t, interaction_chi2=lr, df=k, interaction_p=p_lr)
            for r in RACES[1:]:
                est, se, p = did(cells, cov, r)
                row[f"DiD_{r}"] = est * 100
                row[f"p_{r}"] = p
            rows_h3.append(row)
    h2, h3, cells = pd.DataFrame(rows_h2), pd.DataFrame(rows_h3), pd.DataFrame(rows_cells)
    h2.to_csv(os.path.join(args.out, "h2_race_main_effects.csv"), index=False)
    h3.to_csv(os.path.join(args.out, "h3_relational.csv"), index=False)
    cells.to_csv(os.path.join(args.out, "cells_husband_share.csv"), index=False)
    pd.set_option("display.width", 200)
    print("H2 joint tests (additive model)\n", h2.round(4).to_string(index=False))
    print("\nH3 relational effects (DiD in percentage points of husband's share)\n", h3.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
