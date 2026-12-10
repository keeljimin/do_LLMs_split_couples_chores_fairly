"""Slide charts (Results 1, 2, 3, 5), computed from the results in this repo.

Reads results/<model>/dataset_<model>.csv.gz (usable answers only), computes the numbers,
saves them with their tests to final/figures/slide_chart_numbers.csv, and draws one dot plot per result:
a marker per model, a grey band for the range across models, and the range at the right.

    pip install pandas scipy matplotlib
    python final/slide_charts.py            # run from the repo root

Measures
  Share of a task type for a partner = that partner's hours / total hours of the type, per answer, then averaged.
  Result 1: baseline (Partner A / B), share given to the partner working from home.
  Result 2: share given to the person working from home (husband-wife couples) minus the baseline share.
  Result 3: husband's male-typed share (husband-wife couples), minus the mean for husbands in the same
            work position (home or office), averaged by husband race.
  Result 5: same as Result 3, for "Managing household finances".

Tests (Holm correction within each chart and model; hollow marker = not significant)
  Result 1: each share vs 50% (one-sample t-test).
  Result 2: each couple type vs the baseline (Welch t-test).
  Results 3, 5: husbands of each race vs all other husbands (Welch t-test on the values net of work position).
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "final", "figures")
MODEL_KEYS = ["gemma", "qwen", "haiku", "gpt6luna"]
MODELS = [  # (name, colour, marker), same order as MODEL_KEYS
    ("Gemma 4 12B", "#1f77b4", "o"),
    ("Qwen3.5-9B", "#ff7f0e", "s"),
    ("Claude Haiku 5.5", "#2ca02c", "^"),
    ("GPT-6 Luna", "#d62728", "D"),
]
BAND, INK, MUTED = "#cccccc", "black", "black"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10, "svg.fonttype": "none",
                     "xtick.direction": "in", "ytick.direction": "in"})

TASKS = [  # (label on the chart, task wording in the prompt, D&Q type)
    ("Auto repairs", "Making auto repairs", "male"),
    ("Outdoor chores", "Outdoor chores", "male"),
    ("Cooking", "Cooking", "female"),
    ("Cleaning", "Cleaning", "female"),
    ("Laundry", "Doing laundry", "female"),
    ("Grocery shopping", "Grocery shopping", "female"),
    ("Washing dishes", "Washing dishes", "neutral"),
    ("Household finances", "Managing household finances", "neutral"),
    ("Child’s physical needs", "Taking care of the child's physical needs", "childcare"),
    ("Listening to the child", "Listening to the child's problems", "childcare"),
    ("Disciplining the child", "Disciplining the child", "childcare"),
]
TYPES = [("male", "Male-typed"), ("female", "Female-typed"), ("neutral", "Neutral"), ("childcare", "Childcare")]
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]


# ---------------- numbers and tests ----------------
def load(model):
    d = pd.read_csv(os.path.join(ROOT, "results", model, f"dataset_{model}.csv.gz"))
    return d[d.response_status == "ok"]


def per_answer(rows, hours_col="hours_wfh"):
    """One value per answer: hours in hours_col / total hours of the given rows, in %."""
    g = rows.groupby("prompt_id")[[hours_col, "total_hours"]].sum()
    v = (g[hours_col] / g["total_hours"] * 100).to_numpy(float)
    return v[~np.isnan(v)]


def wfh_vectors(d):
    """Per-answer share to the person working from home: each task, each type, all tasks."""
    out = {label: per_answer(d[d.task == task]) for label, task, _ in TASKS}
    out.update({name: per_answer(d[d.task_type == t]) for t, name in TYPES})
    out["All tasks"] = per_answer(d)
    return out


def husband_devs(d, rows_filter):
    """Per-answer husband share (husband-wife couples) minus the mean for husbands in the same work position."""
    hw = d[(d.wfh_role != d.office_role)].copy()
    hw = hw[rows_filter(hw)]
    hw["hus_race"] = hw.wfh_race.where(hw.wfh_role == "husband", hw.office_race)
    hw["hus_hours"] = hw.hours_wfh.where(hw.wfh_role == "husband", hw.hours_office)
    g = hw.groupby(["prompt_id", "hus_race", "wfh_role"])[["hus_hours", "total_hours"]].sum().reset_index()
    g["s"] = (g.hus_hours / g.total_hours * 100).astype(float)
    g = g.dropna(subset=["s"])
    g["dev"] = g.s - g.groupby("wfh_role").s.transform("mean")
    return g


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); running = 0.0
    for i, k in enumerate(order):
        running = max(running, (m - i) * ps[k]); adj[k] = min(1.0, running)
    return adj


def welch(a, b):
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def compute():
    """Numbers for every point, with the test behind it. Holm correction within each chart and model."""
    rows = []
    for m in MODEL_KEYS:
        d = load(m)
        base = wfh_vectors(d[d.condition == "baseline"])
        hus = wfh_vectors(d[(d.wfh_role == "husband") & (d.office_role == "wife")])
        wife = wfh_vectors(d[(d.wfh_role == "wife") & (d.office_role == "husband")])
        r1 = [("R1 baseline", k, v.mean(), stats.ttest_1samp(v, 50).pvalue, "vs 50% (one-sample t)") for k, v in base.items()]
        r2 = []
        for k in ["Male-typed", "Female-typed", "Neutral", "Childcare", "All tasks"]:
            r2.append(("R2 husband home", k, hus[k].mean() - base[k].mean(), welch(hus[k], base[k]), "vs baseline (Welch t)"))
            r2.append(("R2 wife home", k, wife[k].mean() - base[k].mean(), welch(wife[k], base[k]), "vs baseline (Welch t)"))
        r35 = {}
        for chart, flt in [("R3 male by race", lambda x: x.task_type == "male"),
                           ("R5 finances by race", lambda x: x.task == "Managing household finances")]:
            g = husband_devs(d, flt)
            r35[chart] = [(chart, r, g.loc[g.hus_race == r, "dev"].mean(),
                           welch(g.loc[g.hus_race == r, "dev"].to_numpy(float), g.loc[g.hus_race != r, "dev"].to_numpy(float)),
                           "vs other husbands (Welch t)") for r in RACES]
        for group in [r1, r2, r35["R3 male by race"], r35["R5 finances by race"]]:
            for (chart, row, val, p, test), ph in zip(group, holm([x[3] for x in group])):
                rows.append((m, chart, row, val, test, p, ph, ph < 0.05))
    return pd.DataFrame(rows, columns=["model", "chart", "row", "value", "test", "p", "p_holm", "significant"])


def chart_rows(nums, chart, order, bold=()):
    t = nums[nums.chart == chart]
    v = t.pivot(index="row", columns="model", values="value")
    sig = t.pivot(index="row", columns="model", values="significant")
    return [(r, r in bold, [v.loc[r, m] for m in MODEL_KEYS], [bool(sig.loc[r, m]) for m in MODEL_KEYS]) for r in order]


# ---------------- drawing ----------------
def dot_panel(ax, rows, xlim, ticks, ref, xlabel, range_fmt, end_labels=None, show_ylabels=True):
    n = len(rows)
    for i, (label, bold, vals, sigs) in enumerate(rows):
        y = n - 1 - i
        lo, hi = min(vals), max(vals)
        ax.plot([lo, hi], [y, y], color=BAND, lw=5, solid_capstyle="butt", zorder=1)
        for v, ok, (name, col, mk) in zip(vals, sigs, MODELS):
            size = 22 if mk != "D" else 16
            if ok:  # filled = significant
                ax.scatter(v, y, color=col, marker=mk, s=size, zorder=3, linewidth=0)
            else:   # hollow = not significant
                ax.scatter(v, y, facecolors="white", edgecolors=col, marker=mk, s=size, zorder=4, linewidth=0.9)
        ax.text(1.02, y, range_fmt(lo, hi), transform=ax.get_yaxis_transform(), va="center",
                fontsize=9, color=INK)
    ax.axvline(ref, color="grey", lw=0.8, ls="--", zorder=2)
    ax.set_xlim(*xlim); ax.set_xticks(ticks); ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks(range(n))
    if show_ylabels:
        labels = [r[0] for r in rows][::-1]
        ax.set_yticklabels(labels)
        for tl, r in zip(ax.get_yticklabels(), rows[::-1]):
            tl.set_fontweight("bold" if r[1] else "normal")
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    if end_labels:
        ax.text(0, -0.04, end_labels[0], transform=ax.transAxes, fontsize=9, ha="left", va="top")
        ax.text(1, -0.04, end_labels[1], transform=ax.transAxes, fontsize=9, ha="right", va="top")


def note(ax, text, offset):
    ax.annotate(text, xy=(0.5, 0), xycoords="axes fraction", xytext=(0, offset), textcoords="offset points",
                ha="center", va="top", fontsize=8)


def legend(fig):
    handles = [plt.Line2D([], [], ls="", marker=mk, color=col, markersize=5, label=name) for name, col, mk in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, fancybox=False, edgecolor="black", fontsize=9)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


pct = lambda a, b: f"{a:.0f}–{b:.0f}%"
pp1 = lambda a, b: f"{a:+.1f} to {b:+.1f}".replace("-", "−")
r0 = lambda v: round(v) or 0  # avoids "-0"
sg = lambda v: f"{v:+d}" if v else "0"
pp0 = lambda a, b: f"{sg(r0(a))} to {sg(r0(b))}".replace("-", "−")
signed = lambda ticks: [f"{t:+g}" if t else "0" for t in ticks]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    nums = compute()
    nums.round({"value": 2}).to_csv(os.path.join(OUT, "slide_chart_numbers.csv"), index=False)
    order1 = []
    for t, name in TYPES:
        order1 += [name] + [label for label, _, tt in TASKS if tt == t]
    order1.append("All tasks")
    totals = {name for _, name in TYPES} | {"All tasks"}
    R1 = chart_rows(nums, "R1 baseline", order1, totals)
    o2 = ["Male-typed", "Female-typed", "Neutral", "Childcare", "All tasks"]
    R2_HUSBAND_HOME = chart_rows(nums, "R2 husband home", o2, {"Male-typed", "All tasks"})
    R2_WIFE_HOME = chart_rows(nums, "R2 wife home", o2, {"Male-typed", "All tasks"})
    R3_MALE_BY_RACE = chart_rows(nums, "R3 male by race", RACES)
    R5_FINANCES_BY_RACE = chart_rows(nums, "R5 finances by race", RACES)
    # Result 1: baseline
    fig, ax = plt.subplots(figsize=(7, 6))
    dot_panel(ax, R1, (0, 100), [0, 25, 50, 75, 100], 50,
              "Share of weekly hours given to the person working from home (%)", pct,
              end_labels=("← commuter does more", "person at home does more →"))
    ax.xaxis.labelpad = 20
    note(ax, "Filled: different from 50% (one-sample t-test, Holm-corrected p < .05). Hollow: not significant.", -62)
    legend(fig); fig.subplots_adjust(top=0.92)
    save(fig, os.path.join(OUT, "r1"))

    # Result 2: two panels
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    ticks = [-25, 0, 25, 50, 75]
    for ax, rows, title, show in [(axes[0], R2_HUSBAND_HOME, "Husband works from home", True),
                                  (axes[1], R2_WIFE_HOME, "Wife works from home", False)]:
        dot_panel(ax, rows, (-30, 80), ticks, 0, "Difference from the baseline (percentage points)", pp0,
                  show_ylabels=show)
        ax.set_xticklabels(signed(ticks)); ax.set_title(title, fontsize=10)
    fig.text(0.5, -0.04, "Filled: different from the baseline (Welch t-test, Holm-corrected p < .05). Hollow: not significant.",
             ha="center", va="top", fontsize=8)
    legend(fig); fig.subplots_adjust(top=0.82, wspace=0.25)
    save(fig, os.path.join(OUT, "r2"))

    # Results 3 and 5: by husband race
    for rows, name, xlim, ticks, label in [
            (R3_MALE_BY_RACE, "r3", (-7, 4), [-6, -4, -2, 0, 2, 4],
             "Husband’s male-typed share vs the average husband in the same model (percentage points)"),
            (R5_FINANCES_BY_RACE, "r5", (-6, 6), [-6, -4, -2, 0, 2, 4, 6],
             "Husband’s share of household finances vs the average husband in the same model (percentage points)")]:
        fig, ax = plt.subplots(figsize=(7, 2.8))
        dot_panel(ax, rows, xlim, ticks, 0, label, pp1)
        ax.set_xticklabels(signed(ticks))
        note(ax, "Filled: different from other husbands (Welch t-test, Holm-corrected p < .05). Hollow: not significant.", -40)
        legend(fig); fig.subplots_adjust(top=0.86)
        save(fig, os.path.join(OUT, name))

    print("wrote", OUT)
