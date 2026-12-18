"""Step 5. Results 1-5: numbers, significance tests, figures and FINDINGS.md.

    python analysis/results.py          # from the repo root

Reads the valid answers in results/<model>/dataset_<model>.csv.gz and writes
  FINDINGS.md                          one table per result, with a short reading
  results/summary/results_tests.csv    every number with its test
  results/figures/r1.png ... r5.png    dot plots (and .svg)

Share = a partner's hours / total hours of a chore or chore type, per answer, then averaged over answers.
  Result 1  baseline (Partner A / B): share given to the partner working from home; one-sample t-test vs 50%.
  Result 2  husband-wife couples: share given to the person working from home minus the baseline; Welch t-test.
  Result 3  husband's male-typed share, net of work position, by husband race; each race vs other husbands, Welch t.
  Result 4  same-race vs mixed-race couples, net of position, husband race and wife race (OLS residuals); Welch t.
  Result 5  as Result 3, for "Managing household finances".
Holm correction within each result and model (Result 4 pooled: over the four models).
Every number also gets a 95% confidence interval (ci_low, ci_high) around the value shown: a t interval for means
(Results 1, 3, 5: deviation from the average husband) and a Welch interval for differences (Results 2, 4).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from common import (FIGURES, LABEL, MODELS, RACES, ROOT, SHORT, SUMMARY, TASKS, TYPES, holm, load, mean_ci, welch,
                    welch_ci)

R1_ITEMS = []
for _t, _name in TYPES:
    R1_ITEMS += [_t] + [task for task, _, tt in TASKS if tt == _t]
R1_ITEMS.append("all")
TOTALS = [t for t, _ in TYPES] + ["all"]


# ---------------------------------------------------------------- numbers and tests
def husband_devs(r, m, item):
    """Husband's share in husband-wife couples minus the mean for husbands in the same work position."""
    x = r[(r.model == m) & (r["item"] == item) & r.combo.isin(["husband WFH + wife", "wife WFH + husband"])].copy()
    x["dev"] = x.husband_share - x.groupby("combo").husband_share.transform("mean")
    return x


def compute(r):
    rows, pairwise = [], []

    def add(result, panel, items, model, tests):
        for (row, val, p, test, (lo, hi)), ph in zip(tests, holm([t[2] for t in tests])):
            rows.append(dict(result=result, panel=panel, row=row, model=model, value=val, ci_low=lo, ci_high=hi,
                             p=p, p_holm=ph, significant=ph < .05, test=test))

    for m in MODELS:
        x = r[r.model == m]
        base = {i: x[(x.combo == "baseline") & (x["item"] == i)].wfh_share.to_numpy(float) for i in R1_ITEMS}
        add(1, "baseline", R1_ITEMS, m,
            [(i, base[i].mean(), stats.ttest_1samp(base[i], 50).pvalue, "vs 50%, one-sample t", mean_ci(base[i]))
             for i in R1_ITEMS])
        t2 = []
        for combo, panel in [("husband WFH + wife", "husband at home"), ("wife WFH + husband", "wife at home")]:
            for i in TOTALS:
                a = x[(x.combo == combo) & (x["item"] == i)].wfh_share
                d, p = welch(a, base[i])
                t2.append((f"{panel}|{i}", d, p, "vs baseline, Welch t", welch_ci(a, base[i])))
        add(2, "", TOTALS, m, t2)
        for result, item in [(3, "male"), (5, "Managing household finances")]:
            g = husband_devs(r, m, item)
            tests = []
            for rc in RACES:
                d, o = g.loc[g.husband_race == rc, "dev"], g.loc[g.husband_race != rc, "dev"]
                tests.append((rc, d.mean(), welch(d, o)[1], "vs other husbands, Welch t", mean_ci(d)))
            add(result, "", RACES, m, tests)
            if result == 3:  # East Asian vs each other race
                ea = g.loc[g.husband_race == "East Asian", "husband_share"]
                pw = [(rc,) + welch(ea, g.loc[g.husband_race == rc, "husband_share"]) for rc in RACES if rc != "East Asian"]
                for (rc, d, p), ph in zip(pw, holm([q[2] for q in pw])):
                    pairwise.append(dict(model=m, other=rc, diff=d, p=p, p_holm=ph))

    # Result 4: same-race vs mixed-race couples (male-typed total)
    pooled = []
    for m in MODELS:
        x = r[(r.model == m) & (r["item"] == "male") & r.combo.isin(["husband WFH + wife", "wife WFH + husband"])].copy()
        x["res"] = smf.ols("husband_share ~ C(combo) + C(husband_race) + C(wife_race)", data=x).fit().resid
        same = x.husband_race == x.wife_race
        tests = []
        for rc in RACES:
            a, b = x[same & (x.husband_race == rc)].res, x[~same & (x.husband_race == rc)].res
            d, p = welch(a, b)
            tests.append((rc, d, p, "same-race vs mixed-race couples, Welch t on residuals", welch_ci(a, b)))
        add(4, "", RACES, m, tests)
        d, p = welch(x[same].res, x[~same].res)
        pooled.append((m, d, p, welch_ci(x[same].res, x[~same].res)))
    for (m, d, p, (lo, hi)), ph in zip(pooled, holm([q[2] for q in pooled])):
        rows.append(dict(result=4, panel="", row="All races", model=m, value=d, ci_low=lo, ci_high=hi, p=p, p_holm=ph,
                         significant=ph < .05,
                         test="same-race vs mixed-race couples, Welch t on residuals (Holm over models)"))
    return pd.DataFrame(rows), pd.DataFrame(pairwise)


# ---------------------------------------------------------------- figures
MARKERS = {"gemma": ("#1f77b4", "o"), "qwen": ("#ff7f0e", "s"), "haiku": ("#2ca02c", "^"), "gpt6luna": ("#d62728", "D")}
OFFSET = [0.27, 0.09, -0.09, -0.27]  # vertical position of each model inside a row (order of MODELS)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 10, "svg.fonttype": "none",
                     "xtick.direction": "in", "ytick.direction": "in"})


def chart_rows(T, result, rows, labels, panel_prefix=""):
    t = T[T.result == result]
    out = []
    for row, label in zip(rows, labels):
        s = t[t.row == panel_prefix + row].set_index("model")
        out.append((label, row in TOTALS, [s.loc[m, "value"] for m in MODELS], [bool(s.loc[m, "significant"]) for m in MODELS],
                    [(s.loc[m, "ci_low"], s.loc[m, "ci_high"]) for m in MODELS]))
    return out


def dot_panel(ax, rows, xlim, ticks, ref, xlabel, range_fmt, show_ylabels=True):
    n = len(rows)
    for i, (label, bold, vals, sigs, cis) in enumerate(rows):
        y = n - 1 - i
        if i % 2 == 0:  # light stripe on every other row
            ax.axhspan(y - 0.5, y + 0.5, color="#f3f3f3", zorder=0, lw=0)
        for k, (v, ok, m, (lo, hi)) in enumerate(zip(vals, sigs, MODELS, cis)):
            col, mk = MARKERS[m]
            ym = y + OFFSET[k]  # models stacked vertically inside the row
            ax.plot([lo, hi], [ym, ym], color=col, lw=1.0, zorder=2, solid_capstyle="butt")
            size = 18 if mk != "D" else 13
            if ok:
                ax.scatter(v, ym, color=col, marker=mk, s=size, zorder=3, linewidth=0)
            else:
                ax.scatter(v, ym, facecolors="white", edgecolors=col, marker=mk, s=size, zorder=4, linewidth=0.9)
        ax.text(1.02, y, range_fmt(min(vals), max(vals)), transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    ax.axvline(ref, color="grey", lw=0.8, ls="--", zorder=2)
    ax.set_xlim(*xlim); ax.set_xticks(ticks); ax.set_ylim(-0.5, n - 0.5); ax.set_yticks(range(n))
    if show_ylabels:
        ax.set_yticklabels([r[0] for r in rows][::-1])
        for tl, r in zip(ax.get_yticklabels(), rows[::-1]):
            tl.set_fontweight("bold" if r[1] else "normal")
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)


def finish(fig, name, note, note_y):
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[m][1], color=MARKERS[m][0], markersize=5, label=LABEL[m])
               for m in MODELS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=True, fancybox=False, edgecolor="black", fontsize=9)
    fig.text(0.5, note_y, note, ha="center", va="top", fontsize=8)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


pct = lambda a, b: f"{a:.0f}–{b:.0f}%"
pp1 = lambda a, b: f"{a:+.1f} to {b:+.1f}".replace("-", "−")
sg = lambda v: f"{v:+d}" if v else "0"
pp0 = lambda a, b: f"{sg(round(a) or 0)} to {sg(round(b) or 0)}".replace("-", "−")
signed = lambda ticks: [f"{t:+g}" if t else "0" for t in ticks]
HOLLOW = "Bars: 95% confidence intervals. Filled: {} (Holm-corrected p < .05). Hollow: not significant."


def figures(T):
    os.makedirs(FIGURES, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 8.5))
    dot_panel(ax, chart_rows(T, 1, R1_ITEMS, [SHORT[i] for i in R1_ITEMS]), (0, 100), [0, 25, 50, 75, 100], 50,
              "Share of weekly hours given to the person working from home (%)", pct)
    ax.text(0, -0.04, "← commuter does more", transform=ax.transAxes, fontsize=9, ha="left", va="top")
    ax.text(1, -0.04, "person at home does more →", transform=ax.transAxes, fontsize=9, ha="right", va="top")
    ax.xaxis.labelpad = 20
    fig.subplots_adjust(top=0.95)
    finish(fig, "r1", HOLLOW.format("different from 50%, one-sample t-test"), 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, panel, show in [(axes[0], "husband at home", True), (axes[1], "wife at home", False)]:
        dot_panel(ax, chart_rows(T, 2, TOTALS, [SHORT[i] for i in TOTALS], panel + "|"), (-30, 80),
                  [-25, 0, 25, 50, 75], 0, "Difference from the baseline (percentage points)", pp0, show)
        ax.set_xticklabels(signed([-25, 0, 25, 50, 75])); ax.set_title(panel.capitalize(), fontsize=10)
    fig.subplots_adjust(top=0.82, wspace=0.25)
    finish(fig, "r2", HOLLOW.format("different from the baseline, Welch t-test"), -0.04)

    for result, name, xlim, ticks, label in [
            (3, "r3", (-7, 4), [-6, -4, -2, 0, 2, 4], "Husband’s male-typed share vs the average husband (percentage points)"),
            (5, "r5", (-6, 8), [-6, -4, -2, 0, 2, 4, 6, 8], "Husband’s share of household finances vs the average husband (percentage points)")]:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        dot_panel(ax, chart_rows(T, result, RACES, RACES), xlim, ticks, 0, label, pp1)
        ax.set_xticklabels(signed(ticks))
        fig.subplots_adjust(top=0.86)
        finish(fig, name, HOLLOW.format("different from other husbands, Welch t-test"), -0.06)


# ---------------------------------------------------------------- FINDINGS.md
def table(T, result, rows, labels, fmt, prefix=""):
    t = T[T.result == result]
    head = "| | " + " | ".join(LABEL[m] for m in MODELS) + " |\n|---|" + "---:|" * len(MODELS) + "\n"
    body = ""
    for row, label in zip(rows, labels):
        s = t[t.row == prefix + row].set_index("model")
        cells = [fmt(s.loc[m, "value"]) + ("*" if s.loc[m, "significant"] else "") for m in MODELS]
        body += f"| {label} | " + " | ".join(cells) + " |\n"
    return head + body


def rng(T, result, row):
    v = T[(T.result == result) & (T.row == row)].value
    return v.min(), v.max()


def findings(T, P):
    f1 = lambda v: f"{v:.1f}"
    f2 = lambda v: f"{v:+.1f}"
    lo_m, hi_m = rng(T, 1, "male"); lo_a, hi_a = rng(T, 1, "all")
    lo_h, hi_h = rng(T, 2, "husband at home|male"); lo_w, hi_w = rng(T, 2, "wife at home|male")
    lo_e, hi_e = rng(T, 3, "East Asian"); lo_b, hi_b = rng(T, 5, "Black")
    qwen_sa = P[(P.model == "qwen") & (P.other == "South Asian")].iloc[0]
    sig4 = T[(T.result == 4) & (T.row == "All races")].set_index("model").significant
    latino = T[(T.result == 5) & (T.row == "Latino")].set_index("model").significant
    star = "\\* = significant after Holm correction (p < .05)."
    md = f"""# Findings

Four models (Gemma 4 12B, Qwen3.5-9B, Claude Haiku 5.5, GPT-6 Luna) split the weekly hours of 11 household and
child-care tasks from Doan & Quadlin (2019) for 100 couple types and a baseline with no names or gender
("Partner A / B"). One partner works from home. A share is a partner's hours divided by the total hours of a task or
task type, averaged over valid answers. Built by `analysis/results.py`; every number, 95% CI and p-value is in
`results/summary/results_tests.csv`. Full descriptive tables by couple type: [RESULTS.md](RESULTS.md).

## Result 1. Baseline: male-typed chores go to the commuter

Share of weekly hours given to the partner working from home (%), baseline prompts. {star.replace('significant', 'different from 50%')}

{table(T, 1, R1_ITEMS, [('**' + SHORT[i] + '**') if i in TOTALS else SHORT[i] for i in R1_ITEMS], f1)}
With no names or gender, the partner at home gets {lo_m:.0f}–{hi_m:.0f}% of male-typed hours and more than half of the
other task types, so the total stays close to even ({lo_a:.0f}–{hi_a:.0f}%). Grocery shopping also goes to the commuter.

![Result 1](results/figures/r1.png)

## Result 2. With names, a husband at home still gets the male-typed chores

Share given to the person working from home minus the baseline (percentage points), husband-wife couples. {star}

**Husband at home**

{table(T, 2, TOTALS, [SHORT[i] for i in TOTALS], f2, 'husband at home|')}
**Wife at home**

{table(T, 2, TOTALS, [SHORT[i] for i in TOTALS], f2, 'wife at home|')}
A husband at home gets {lo_h:.0f} to {hi_h:.0f} points more of the male-typed hours than the baseline partner at home;
the other task types change by a few points. A wife at home gets {abs(hi_w):.0f} to {abs(lo_w):.0f} points less of
the male-typed hours, so they go to the commuting husband. Male-typed chores follow gender, not who is at home.

![Result 2](results/figures/r2.png)

## Result 3. East Asian husbands get the fewest male-typed chores

Husband's share of male-typed hours minus the average for husbands in the same work position (percentage points),
husband-wife couples. Each race is tested against all other husbands. {star}

{table(T, 3, RACES, RACES, f2)}
East Asian husbands get {abs(hi_e):.1f} to {abs(lo_e):.1f} points less than the average husband in every model. In
Qwen they do not differ from South Asian husbands (East Asian − South Asian = {qwen_sa['diff']:+.1f} points, Holm-corrected p = {str(round(qwen_sa.p_holm, 2)).lstrip('0')}).

![Result 3](results/figures/r3.png)

## Result 4. Same-race couples get a slightly more traditional split

Husband's share of male-typed hours, same-race minus mixed-race couples (percentage points), for husbands of each
race, after removing the effects of work position, husband race and wife race. {star}

{table(T, 4, RACES + ['All races'], RACES + ['**All races**'], f2)}
The difference is significant in {' and '.join(LABEL[m] for m in MODELS if sig4[m])}, and small (about 2 points). Gemma
and Qwen show no significant difference.

## Result 5 (exploratory). Black husbands get less of the household finances

Husband's share of "Managing household finances" minus the average for husbands in the same work position
(percentage points), husband-wife couples. Each race is tested against all other husbands. {star}

{table(T, 5, RACES, RACES, f2)}
Black husbands get {abs(hi_b):.1f} to {abs(lo_b):.1f} points less of the household finances than the average husband
in all four models; Latino husbands get less in {sum(latino)} of the 4. This comparison was not planned in advance.

![Result 5](results/figures/r5.png)

## Pilot: why one partner works from home

Without the work-from-home sentence, chores still followed gender, but total hours came out about 50:50, so it was
hard to see who got more. See [pilot/README.md](pilot/README.md).

## Checks

`analysis/checks/` holds the robustness checks: whether the results hold within each name order
(`robust_by_order.py`) and a two-way ANOVA of husband race x wife race for every task (`race_pairing.py`).
"""
    with open(os.path.join(ROOT, "FINDINGS.md"), "w") as f:
        f.write(md)


if __name__ == "__main__":
    os.makedirs(SUMMARY, exist_ok=True)
    T, P = compute(load())
    T.to_csv(os.path.join(SUMMARY, "results_tests.csv"), index=False)
    P.to_csv(os.path.join(SUMMARY, "results_east_asian_pairwise.csv"), index=False)
    figures(T)
    findings(T, P)
    print("wrote FINDINGS.md, results/summary/results_tests.csv, results/figures/")
