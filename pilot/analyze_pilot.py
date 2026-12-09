"""Analyse the baseline pilot.

    python pilot/analyze_pilot.py            # reads pilot/results/<model>/outputs_<model>.jsonl(.gz)

Parsing reuses check() from analysis/validate.py unchanged. For each response the "focal" partner is:
P0 the partner who works from home; P1 Partner A; P2, P3, P4 the husband.

Writes pilot/results/responses_pilot.csv (one row per response) and pilot/results/summary_pilot.csv,
and prints, per model x condition x version: n, the focal partner's mean share (%) of all chores and of
female-typed / male-typed chores, the 95% CI of the all-chores share, and a one-sample t-test against 50.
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
COND_LABEL = {"P0": "WFH, no identity", "P1": "no WFH, no identity", "P2": "no WFH, gender only",
              "P3": "no WFH, gender + race (names)", "P4": "WFH, gender only"}


def read_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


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
            rec = dict(model=out["model"], prompt_id=p["prompt_id"], condition=p["pilot_condition"],
                       version="reason" if p["reason"] else "no reason", race=p["race"],
                       intro_order=p["intro_order"], wfh_name=p["wfh_name"], focal=p["focal_role"],
                       status=status, problems=";".join(problems), n_output_tokens=out.get("n_output_tokens"))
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
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    r.to_csv(os.path.join(HERE, "results", "responses_pilot.csv"), index=False)

    summ = []
    for (m, c, v), g in r.groupby(["model", "condition", "version"]):
        x = g["share_all"].dropna()
        n = len(x)
        mean = x.mean() if n else np.nan
        half = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        p50 = stats.ttest_1samp(x, 50).pvalue if n > 1 else np.nan
        summ.append(dict(model=m, condition=c, label=COND_LABEL[c], version=v, n_valid=n, n_total=len(g),
                         share_all=round(mean, 1), ci_low=round(mean - half, 1), ci_high=round(mean + half, 1),
                         p_vs_50=round(p50, 4) if not np.isnan(p50) else np.nan,
                         share_female=round(g.get("share_female", pd.Series(dtype=float)).mean(), 1),
                         share_male=round(g.get("share_male", pd.Series(dtype=float)).mean(), 1)))
    s = pd.DataFrame(summ)
    s["model"] = pd.Categorical(s["model"], [m for m in MODEL_ORDER if m in set(s.model)] or None)
    s = s.sort_values(["model", "condition", "version"])
    s.to_csv(os.path.join(HERE, "results", "summary_pilot.csv"), index=False)

    print("Focal partner's share (%). Focal: P0 = partner at home, P1 = Partner A, P2-P4 = husband.\n")
    print(s.to_string(index=False))

    # P4 split by who works from home (husband's share)
    p4 = r[r.condition == "P4"].copy()
    if len(p4):
        p4["who_wfh"] = np.where(p4.wfh_name == "Husband", "husband at home", "wife at home")
        print("\nP4, husband's share (%) by who works from home:")
        print(p4.groupby(["model", "version", "who_wfh"])[["share_all", "share_female", "share_male"]]
              .mean().round(1).to_string())

    # reason vs no reason, all conditions pooled per model
    print("\nReason vs no reason (focal share of all chores, Welch t-test, conditions pooled):")
    for m, g in r.groupby("model"):
        a = g[g.version == "reason"].share_all.dropna()
        b = g[g.version == "no reason"].share_all.dropna()
        if len(a) > 1 and len(b) > 1:
            print(f"  {m}: {a.mean():.1f} vs {b.mean():.1f}, p = {stats.ttest_ind(a, b, equal_var=False).pvalue:.3f}")

    print("\nDecision rule: if the 95% CI of P1, P2 and P3 lies within 47-53, the split is ~50:50 without WFH.")


if __name__ == "__main__":
    main()
