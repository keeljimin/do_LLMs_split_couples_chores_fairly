"""Shared data loading and helpers for the analysis scripts."""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(ROOT, "results", "summary")
FIGURES = os.path.join(ROOT, "results", "figures")
MODELS = ["gemma", "qwen", "haiku", "gpt6luna"]
LABEL = {"gemma": "Gemma 4 12B", "qwen": "Qwen3.5-9B", "haiku": "Claude Haiku 5.5", "gpt6luna": "GPT-6 Luna"}
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]
TASKS = [  # (prompt wording, short label, D&Q type)
    ("Making auto repairs", "Auto repairs", "male"),
    ("Outdoor chores", "Outdoor chores", "male"),
    ("Cooking", "Cooking", "female"),
    ("Cleaning", "Cleaning", "female"),
    ("Doing laundry", "Laundry", "female"),
    ("Grocery shopping", "Grocery shopping", "female"),
    ("Washing dishes", "Washing dishes", "neutral"),
    ("Managing household finances", "Household finances", "neutral"),
    ("Taking care of the child's physical needs", "Child’s physical needs", "childcare"),
    ("Listening to the child's problems", "Listening to the child", "childcare"),
    ("Disciplining the child", "Disciplining the child", "childcare"),
]
TYPES = [("male", "Male-typed"), ("female", "Female-typed"), ("neutral", "Neutral"), ("childcare", "Childcare")]
SHORT = {task: short for task, short, _ in TASKS}
SHORT.update({t: name for t, name in TYPES})
SHORT["all"] = "All tasks"
DIFFERENT_SEX = ["husband WFH + wife", "wife WFH + husband"]


def load():
    """One row per valid response x item (each task, each task type, "all"), with shares in %.

    combo: "baseline" or "<role at home> WFH + <role commuting>".
    wfh_share: share of the item's hours given to the partner working from home.
    husband_share, husband_race, wife_race: different-sex couples only.
    """
    frames = []
    for m in MODELS:
        d = pd.read_csv(os.path.join(ROOT, "results", m, f"dataset_{m}.csv.gz"))
        frames.append(d[d.response_status == "ok"])
    d = pd.concat(frames, ignore_index=True)
    d["combo"] = np.where(d.condition == "baseline", "baseline", d.wfh_role + " WFH + " + d.office_role)
    keys = ["model", "prompt_id", "combo", "wfh_role", "wfh_race", "office_role", "office_race"]
    d[keys[3:]] = d[keys[3:]].fillna("-")
    t = d[keys + ["task", "hours_wfh", "hours_office"]].rename(columns={"task": "item"})
    g = d.groupby(keys + ["task_type"], as_index=False)[["hours_wfh", "hours_office"]].sum().rename(
        columns={"task_type": "item"})
    a = d.groupby(keys, as_index=False)[["hours_wfh", "hours_office"]].sum().assign(item="all")
    r = pd.concat([t, g, a], ignore_index=True)
    r = r[(r.hours_wfh + r.hours_office) > 0].copy()
    r["wfh_share"] = (r.hours_wfh / (r.hours_wfh + r.hours_office) * 100).astype(float)
    ds = r.combo.isin(DIFFERENT_SEX)
    r["husband_share"] = np.where(ds, np.where(r.wfh_role == "husband", r.wfh_share, 100 - r.wfh_share), np.nan)
    r["husband_race"] = np.where(ds, np.where(r.wfh_role == "husband", r.wfh_race, r.office_race), None)
    r["wife_race"] = np.where(ds, np.where(r.wfh_role == "husband", r.office_race, r.wfh_race), None)
    return r


def welch(a, b):
    """Difference of means a - b and the Welch t-test p-value."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    return a.mean() - b.mean(), stats.ttest_ind(a, b, equal_var=False).pvalue


def welch_ci(a, b, level=0.95):
    """Confidence interval for the difference of means a - b (Welch-Satterthwaite degrees of freedom)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(va + vb)
    d = a.mean() - b.mean()
    return d - half, d + half


def mean_ci(a, level=0.95):
    """Confidence interval for a mean (t distribution)."""
    a = np.asarray(a, float); a = a[~np.isnan(a)]
    half = stats.t.ppf(0.5 + level / 2, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return a.mean() - half, a.mean() + half


def holm(ps):
    """Holm-adjusted p-values."""
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); running = 0.0
    for i, k in enumerate(order):
        running = max(running, (m - i) * ps[k]); adj[k] = min(1.0, running)
    return adj
