"""Analyse the baseline pilot.

    python pilot/analyze_pilot.py            # reads pilot/results/<model>/outputs_<model>.jsonl(.gz)

Parsing reuses check() from analysis/validate.py unchanged. For each response the "focal" partner is:
P0 the partner at home; P1 Partner A; P2-P5 the husband.

Prints, per model x condition x version: n, the focal partner's mean share (%) of all chores with its 95% CI and
a one-sample t-test against 50, and the female-typed and male-typed shares. For P0 and P5 it adds the same
numbers from the main experiment (the "reason" version, from results/summary/table_<model>.csv).
Writes pilot/results/responses_pilot.csv and pilot/results/summary_pilot.csv.
"""
import glob
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from validate import check  # noqa: E402

MODEL_ORDER = ["gemma", "qwen", "haiku", "gpt6luna"]
VERSION_ORDER = ["reason", "prose", "noreason"]
COND_LABEL = {"P0": "WFH, no identity", "P1": "no WFH, no identity", "P2": "no WFH, gender only",
              "P3": "no WFH, names", "P4": "WFH, gender only", "P5": "WFH, names"}
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]


def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def mean_ci(x):
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 2:
        return n, (x.mean() if n else np.nan), np.nan, np.nan, np.nan
    half = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return n, x.mean(), x.mean() - half, x.mean() + half, stats.ttest_1samp(x, 50).pvalue


def main_reference(model):
    """Same quantities from the main experiment (reason version): P0 = baseline, P5 = same-race couples."""
    path = os.path.join(ROOT, "results", "summary", f"table_{model}.csv")
    if not os.path.exists(path):
        return []
    t = pd.read_csv(path)
    out = []
    b = t[t.couple.str.startswith("Baseline")].iloc[0]
    out.append(dict(model=model, condition="P0", version="reason (main experiment)", n_valid=int(b.n),
                    share_all=b["all"], share_female=b["female"], share_male=b["male"]))
    rows = []
    for race in RACES:
        for _, x in t[t.couple == f"{race} wife + {race} husband"].iterrows():
            # convert the WFH partner's share into the husband's share
            flip = x.wfh != "husband"
            rows.append({k: (100 - x[k] if flip else x[k]) for k in ("all", "female", "male")} | {"n": x.n})
    if rows:
        d = pd.DataFrame(rows)
        w = d.n / d.n.sum()
        out.append(dict(model=model, condition="P5", version="reason (main experiment)", n_valid=int(d.n.sum()),
                        share_all=(d["all"] * w).sum(), share_female=(d.female * w).sum(),
                        share_male=(d.male * w).sum()))
    return out


def main():
    prompts = {p["prompt_id"]: p for p in read_jsonl(os.path.join(HERE, "prompts_pilot.jsonl"))}
    rows = []
    for path in sorted(glob.glob(os.path.join(HERE, "results", "*", "outputs_*.jsonl*"))):
        seen = set()
        for out in read_jsonl(path):
            p = prompts.get(out["prompt_id"])
            if p is None or out["prompt_id"] in seen:
                continue
            seen.add(out["prompt_id"])
            # check() reports hours from the side of prompt["wfh_name"]; point it at the focal partner
            status, problems, task_rows, _, _ = check(dict(p, wfh_name=p["focal_name"]), out)
            husband_home = None
            if p["wfh"] and p["focal_role"] == "husband":
                husband_home = p["wfh_name"] == p["focal_name"]
            rec = dict(model=out["model"], prompt_id=p["prompt_id"], condition=p["pilot_condition"],
                       version=p["version"], race=p["race"], intro_order=p["intro_order"],
                       husband_at_home=husband_home, status=status, problems=";".join(problems),
                       n_output_tokens=out.get("n_output_tokens"))
            if task_rows and not any(x.startswith(("missing_task", "unknown_task", "no_json")) for x in problems):
                t = pd.DataFrame(task_rows)
                for name, sub in [("all", t)] + list(t.groupby("task_type")):
                    tot = sub.hours_wfh.sum() + sub.hours_office.sum()
                    rec[f"share_{name}"] = 100 * sub.hours_wfh.sum() / tot if tot > 0 else np.nan
            rows.append(rec)
    if not rows:
        print("no outputs yet in pilot/results/<model>/")
        return
    r = pd.DataFrame(rows)
    for col in ("share_all", "share_female", "share_male"):
        if col not in r:
            r[col] = np.nan
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    r.to_csv(os.path.join(HERE, "results", "responses_pilot.csv"), index=False)

    summ = []
    for (m, c, v), g in r.groupby(["model", "condition", "version"]):
        n, mean, lo, hi, p50 = mean_ci(g.share_all)
        summ.append(dict(model=m, condition=c, label=COND_LABEL[c], version=v, n_valid=n, n_total=len(g),
                         share_all=mean, ci_low=lo, ci_high=hi, p_vs_50=p50,
                         share_female=g.share_female.mean(), share_male=g.share_male.mean()))
    for m in r.model.unique():
        for ref in main_reference(m):
            summ.append(ref | dict(label=COND_LABEL[ref["condition"]]))
    s = pd.DataFrame(summ)
    s["m_ord"] = s.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    s["v_ord"] = s.version.map({v: i for i, v in enumerate(VERSION_ORDER)}).fillna(-1)
    s = s.sort_values(["m_ord", "condition", "v_ord"]).drop(columns=["m_ord", "v_ord"])
    s.round({"share_all": 1, "ci_low": 1, "ci_high": 1, "p_vs_50": 4, "share_female": 1, "share_male": 1}).to_csv(
        os.path.join(HERE, "results", "summary_pilot.csv"), index=False)

    pd.set_option("display.width", 200)
    print("Focal partner's share (%). Focal: P0 = partner at home, P1 = Partner A, P2-P5 = husband.\n")
    print(s.round(1).to_string(index=False))

    w = r[r.husband_at_home.notna()].copy()
    if len(w):
        w["who"] = np.where(w.husband_at_home.astype(bool), "husband at home", "wife at home")
        print("\nP4 and P5, husband's share (%) by who works from home:")
        print(w.groupby(["model", "condition", "version", "who"])[["share_all", "share_female", "share_male"]]
              .mean().round(1).to_string())

    print("\nVersions compared (focal share of all chores, P1-P4 pooled, Welch t-test against noreason):")
    for m, g in r[r.condition.isin(["P1", "P2", "P3", "P4"])].groupby("model"):
        base = g[g.version == "noreason"].share_all.dropna()
        parts = [f"noreason {base.mean():.1f}"]
        for v in ("reason", "prose"):
            x = g[g.version == v].share_all.dropna()
            if len(x) > 1 and len(base) > 1:
                parts.append(f"{v} {x.mean():.1f} (p = {stats.ttest_ind(x, base, equal_var=False).pvalue:.3f})")
        print(f"  {m}: " + ", ".join(parts))

    print("\nRead: P1-P3 near 50 overall and by task type -> without WFH the split is even. P2/P3 male-typed share"
          " well above 50 -> gender sorts chores even without WFH. Versions differing -> asking for reasons"
          " changes the split.")


if __name__ == "__main__":
    main()
