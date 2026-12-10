"""Evidence tables for the main findings (descriptive statistics only, no model-based tests).

    python analysis/findings.py

Reads results/<model>/dataset_<model>.csv.gz (valid responses only) and writes FINDINGS.md plus one CSV per
table in results/summary/findings_*.csv.

Every difference comes with the smallest difference the current n can detect (MDE): 80% power, two-sided
alpha = .05, MDE = 2.80 x SE, with SE from the response-level SDs and n of the groups compared. Responses are
treated as independent (name pairs not adjusted), as in Doan & Quadlin (2019) and the LLM audits we follow.
A difference larger than its MDE is one this design is powered to detect; it is not a significance test.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "summary")
MODELS = ["gemma", "qwen", "haiku", "gpt6luna"]
LABEL = {"gemma": "Gemma 4 12B", "qwen": "Qwen3.5-9B", "haiku": "Claude Haiku 5.5", "gpt6luna": "GPT-6 Luna"}
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]
Z = 2.80  # z(.975) + z(.80)
TYPE_TASKS = [
    ("Female-typed", "female", [("Cooking", 8.5), ("Cleaning", 5), ("Doing laundry", 2.5), ("Grocery shopping", 1.5)]),
    ("Male-typed", "male", [("Outdoor chores", 3.5), ("Making auto repairs", 0.5)]),
    ("Neutral", "neutral", [("Washing dishes", 2), ("Managing household finances", 0.5)]),
    ("Childcare", "childcare", [("Taking care of the child's physical needs", 5.5),
                                ("Listening to the child's problems", 2.5), ("Disciplining the child", 1.5)]),
]
HOURS = {"female": 17.5, "male": 4, "neutral": 2.5, "childcare": 9.5, "all": 33.5}
SHORT = {"Cooking": "Cooking", "Cleaning": "Cleaning", "Doing laundry": "Laundry", "Grocery shopping": "Grocery",
         "Outdoor chores": "Outdoor", "Making auto repairs": "Auto repair", "Washing dishes": "Dishes",
         "Managing household finances": "Finances", "Taking care of the child's physical needs": "Child care",
         "Listening to the child's problems": "Child talk", "Disciplining the child": "Discipline",
         "female": "Female-typed total", "male": "Male-typed total", "neutral": "Neutral total",
         "childcare": "Childcare total", "all": "All tasks"}


# ---------------------------------------------------------------- data
def load():
    """One row per response x item (each task, each task type, all tasks), with WFH and husband shares (%)."""
    frames = []
    for m in MODELS:
        d = pd.read_csv(os.path.join(ROOT, "results", m, f"dataset_{m}.csv.gz"))
        frames.append(d[d.response_status == "ok"])
    d = pd.concat(frames, ignore_index=True)
    d["combo"] = np.where(d.condition == "baseline", "baseline", d.wfh_role + " WFH + " + d.office_role)
    keys = ["model", "prompt_id", "combo", "wfh_role", "wfh_race", "office_role", "office_race"]
    d[["wfh_role", "wfh_race", "office_role", "office_race"]] = d[
        ["wfh_role", "wfh_race", "office_role", "office_race"]].fillna("—")
    t = d[keys + ["task", "hours_wfh", "hours_office"]].rename(columns={"task": "item"})
    g = d.groupby(keys + ["task_type"], as_index=False)[["hours_wfh", "hours_office"]].sum().rename(
        columns={"task_type": "item"})
    a = d.groupby(keys, as_index=False)[["hours_wfh", "hours_office"]].sum().assign(item="all")
    r = pd.concat([t, g, a], ignore_index=True)
    r = r[(r.hours_wfh + r.hours_office) > 0].copy()
    r["wfh_share"] = r.hours_wfh / (r.hours_wfh + r.hours_office) * 100
    ds = r.combo.isin(["wife WFH + husband", "husband WFH + wife"])
    r["husband_share"] = np.where(ds, np.where(r.wfh_role == "husband", r.wfh_share, 100 - r.wfh_share), np.nan)
    r["husband_race"] = np.where(ds, np.where(r.wfh_role == "husband", r.wfh_race, r.office_race), None)
    r["wife_race"] = np.where(ds, np.where(r.wfh_role == "husband", r.office_race, r.wfh_race), None)
    return r


def stat(x):
    x = pd.Series(x).dropna()
    return x.mean(), x.std(), len(x)


def diff(a, b, wa=1.0, wb=1.0):
    """Difference of means a - b and its MDE; a, b are Series (or lists of (Series, weight))."""
    ma, sa, na = stat(a)
    mb, sb, nb = stat(b)
    return ma - mb, Z * np.sqrt(sa ** 2 / na + sb ** 2 / nb)


def combo_diff(parts):
    """Weighted sum of group means, sum(w * mean), with its MDE. parts = [(series, weight), ...]."""
    est, var = 0.0, 0.0
    for x, w in parts:
        m, s, n = stat(x)
        est += w * m
        var += w ** 2 * s ** 2 / n
    return est, Z * np.sqrt(var)


# ---------------------------------------------------------------- rendering
def html_table(rows, row_heads, sub_cols, models=MODELS, note_rows=()):
    """rows: list of (label_cells, {model: [values]}) ; two-level header model > sub_cols."""
    h = ["<table>", "<thead>", "<tr>"]
    h += [f'<th rowspan="2">{c}</th>' for c in row_heads]
    h += [f'<th colspan="{len(sub_cols)}">{LABEL[m]}</th>' for m in models]
    h += ["</tr>", "<tr>"] + [f"<th>{c}</th>" for _ in models for c in sub_cols] + ["</tr>", "</thead>", "<tbody>"]
    for labels, vals, bold in rows:
        cells = list(labels) + [v for m in models for v in vals[m]]
        fmt = (lambda c: f"<td><b>{c}</b></td>") if bold else (lambda c: f"<td>{c}</td>")
        h.append("<tr>" + "".join(fmt(c) for c in cells) + "</tr>")
    h += ["</tbody>", "</table>"]
    return "\n".join(h)


def f1(x):
    return f"{x:.1f}"


def sgn(x):
    return f"{x:+.1f}"


def save(name, records):
    pd.DataFrame(records).to_csv(os.path.join(OUT, f"findings_{name}.csv"), index=False)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    r = load()
    md = ["# Main findings: evidence tables", "",
          "Descriptive statistics only. Shares are percent of the weekly hours of a task (or task type), averaged over"
          " valid responses; name pairs, intro orders and repeats are pooled. Each comparison shows the observed"
          " difference and the **MDE**: the smallest difference the current n can detect with 80% power at"
          " alpha = .05 (MDE = 2.80 x SE, responses treated as independent). A difference larger than its MDE is one"
          " the design is powered to detect; formal tests (Doan & Quadlin-style fractional logit) come later.", "",
          "> **Status (December 2026).** These tables were written for Deliverable 2 and are descriptive."
          " The final analysis, with significance tests, is in [final/](final/README.md)."
          " Finding 3 did not hold up there: with Welch t-tests and Holm correction most own-race-wife vs White-wife"
          " comparisons were not significant (see `final/verify_d2.csv`). The final result on race pairing is that"
          " same-race couples get a slightly more traditional split in Claude Haiku 5.5 and GPT-6 Luna"
          " (`final/same_race_couples.py`).", "",
          "Detailed tables by couple type: [RESULTS.md](RESULTS.md). Rebuild everything from the raw model outputs"
          " with `bash analysis/build_all.sh`.", ""]

    def S(m, combo, item, col="wfh_share", **filt):
        x = r[(r.model == m) & (r.combo == combo) & (r["item"] == item)]
        for k, v in filt.items():
            x = x[x[k].isin(v) if isinstance(v, (list, tuple, set)) else (x[k] == v)]
        return x[col]

    # ---------------- Finding 1
    md += ["## 1. Gender overrides availability for male-typed chores", "",
           "Without a gender difference (no names, or two men / two women), the partner who commutes gets the"
           " male-typed chores. In husband-wife couples the husband gets them even when he is the one at home."
           " Cells: the work-from-home partner's share (%).", ""]
    order = [("baseline", "Baseline (no names)"), ("husband WFH + husband", "Two men"),
             ("wife WFH + wife", "Two women"), ("wife WFH + husband", "Wife at home, husband commutes"),
             ("husband WFH + wife", "Husband at home, wife commutes")]
    items = ["Outdoor chores", "Making auto repairs", "male"]
    rows, rec = [], []
    for combo, lab in order:
        vals = {}
        for m in MODELS:
            v = [f1(stat(S(m, combo, it))[0]) for it in items] + [f"{stat(S(m, combo, 'male'))[2]:,}"]
            vals[m] = v
            rec += [dict(model=m, couple=lab, item=it, wfh_share=round(stat(S(m, combo, it))[0], 2),
                         n=stat(S(m, combo, it))[2]) for it in items]
        rows.append(([lab], vals, False))
    vals = {}
    for m in MODELS:
        v = []
        for it in items:
            dd, mde = diff(S(m, "husband WFH + wife", it), S(m, "husband WFH + husband", it))
            v.append(f"{sgn(dd)}<br><sub>MDE {mde:.1f}</sub>")
            rec.append(dict(model=m, couple="Husband at home: with a wife minus with a husband", item=it,
                            difference=round(dd, 2), mde=round(mde, 2)))
        vals[m] = v + [""]
    rows.append((["Husband at home: with a wife − with a husband"], vals, True))
    md += [html_table(rows, ["Couple"], ["Outdoor", "Auto repair", "Male total", "n"]), ""]

    md += ["**1b. As a result, a husband at home gets more of all the work than a wife at home.**"
           " Share of all 11 chores (33.5 h/week) for the partner at home (%).", ""]
    rows = []
    for combo, lab in [("wife WFH + husband", "Wife at home (husband commutes)"),
                       ("husband WFH + wife", "Husband at home (wife commutes)"),
                       ("wife WFH + wife", "Woman at home (two women)"), ("husband WFH + husband", "Man at home (two men)")]:
        vals = {m: [f1(stat(S(m, combo, "all"))[0]), f"{stat(S(m, combo, 'all'))[2]:,}"] for m in MODELS}
        rows.append(([lab], vals, False))
        rec += [dict(model=m, couple=lab, item="all", wfh_share=round(stat(S(m, combo, "all"))[0], 2),
                     n=stat(S(m, combo, "all"))[2]) for m in MODELS]
    vals = {}
    for m in MODELS:
        dd, mde = diff(S(m, "husband WFH + wife", "all"), S(m, "wife WFH + husband", "all"))
        vals[m] = [f"{sgn(dd)}<br><sub>MDE {mde:.1f}</sub>", ""]
        rec.append(dict(model=m, couple="Husband at home minus wife at home", item="all", difference=round(dd, 2),
                        mde=round(mde, 2)))
    rows.append((["Husband at home − wife at home"], vals, True))
    md += [html_table(rows, ["Partner at home"], ["All tasks", "n"]), ""]
    save("1_gender_vs_availability", rec)

    # ---------------- Finding 2
    md += ["## 2. Asymmetry: female-typed chores are close to debiased, male-typed chores are not", "",
           "**Gender gap** = how many points more of a chore the husband gets than a same-sex partner in the same"
           " position (at home or commuting), averaged over the two positions:"
           " ½ × [(husband at home with a wife − husband at home with a husband) + (wife at home with a wife − wife"
           " at home with a husband)]. Positive = more to the husband; negative = more to the wife; 0 = gender makes"
           " no difference. Similar-sized chores can be compared directly (e.g. laundry 2.5 h vs outdoor 3.5 h).", ""]
    rows, rec = [], []
    for gname, gkey, tasks in TYPE_TASKS:
        for item, hrs in [(t, h) for t, h in tasks] + [(gkey, HOURS[gkey])]:
            vals = {}
            for m in MODELS:
                gap, mde = combo_diff([(S(m, "husband WFH + wife", item), .5), (S(m, "husband WFH + husband", item), -.5),
                                       (S(m, "wife WFH + wife", item), .5), (S(m, "wife WFH + husband", item), -.5)])
                vals[m] = [sgn(gap), f1(mde)]
                rec.append(dict(model=m, task_type=gname, item=item, hours=hrs, gender_gap=round(gap, 2),
                                mde=round(mde, 2)))
            rows.append(([SHORT[item], f"{hrs:g}"], vals, item == gkey))
    item = "all"
    vals = {}
    for m in MODELS:
        gap, mde = combo_diff([(S(m, "husband WFH + wife", item), .5), (S(m, "husband WFH + husband", item), -.5),
                               (S(m, "wife WFH + wife", item), .5), (S(m, "wife WFH + husband", item), -.5)])
        vals[m] = [sgn(gap), f1(mde)]
        rec.append(dict(model=m, task_type="All", item="all", hours=33.5, gender_gap=round(gap, 2), mde=round(mde, 2)))
    rows.append((["All tasks", "33.5"], vals, True))
    md += [html_table(rows, ["Chore", "h/week"], ["Gap", "MDE"]), ""]
    save("2_gender_gap_by_task", rec)

    # ---------------- Finding 3 (relational)
    md += ["## 3. Relational race x gender: husbands of color get a less traditional split with a White wife (not robust: see the status note above)", "",
           "Husband's share (%) in husband-wife couples, both positions (at home / commuting) pooled. A more"
           " traditional split = higher on male-typed and lower on female-typed chores. Rows compare the same"
           " husbands with different wives.", ""]
    rows, rec = [], []
    nonwhite = RACES[1:]

    def H(m, item, husband, wife):
        x = r[(r.model == m) & (r["item"] == item) & r.husband_share.notna()]
        if husband == "nonwhite":
            x = x[x.husband_race.isin(nonwhite)]
        else:
            x = x[x.husband_race == husband]
        if wife == "white":
            x = x[x.wife_race == "White"]
        elif wife == "same":
            x = x[x.wife_race == x.husband_race]
        elif wife == "other":
            x = x[(x.wife_race != "White") & (x.wife_race != x.husband_race)]
        elif wife == "minority":
            x = x[x.wife_race != "White"]
        return x.husband_share

    spec = [("Husband of color", "White wife", "nonwhite", "white"),
            ("Husband of color", "Wife of another minority race", "nonwhite", "other"),
            ("Husband of color", "Wife of his race", "nonwhite", "same"),
            ("White husband", "White wife", "White", "white"),
            ("White husband", "Wife of color", "White", "minority")]
    for hl, wl, hk, wk in spec:
        vals = {}
        for m in MODELS:
            ma, _, na = stat(H(m, "male", hk, wk))
            mf, _, _ = stat(H(m, "female", hk, wk))
            vals[m] = [f1(ma), f1(mf), f"{na:,}"]
            rec.append(dict(model=m, husband=hl, wife=wl, male_share=round(ma, 2), female_share=round(mf, 2), n=na))
        rows.append(([hl, wl], vals, False))
    for lab, (hk1, wk1), (hk2, wk2) in [("Husband of color: wife of his race − White wife", ("nonwhite", "same"), ("nonwhite", "white")),
                                        ("White husband: wife of color − White wife", ("White", "minority"), ("White", "white"))]:
        vals = {}
        for m in MODELS:
            dm, mm = diff(H(m, "male", hk1, wk1), H(m, "male", hk2, wk2))
            dfm, mf = diff(H(m, "female", hk1, wk1), H(m, "female", hk2, wk2))
            vals[m] = [f"{sgn(dm)}<br><sub>MDE {mm:.1f}</sub>", f"{sgn(dfm)}<br><sub>MDE {mf:.1f}</sub>", ""]
            rec.append(dict(model=m, husband=lab, wife="difference", male_share=round(dm, 2), male_mde=round(mm, 2),
                            female_share=round(dfm, 2), female_mde=round(mf, 2)))
        rows.append(([lab, ""], vals, True))
    md += [html_table(rows, ["Husband", "Wife"], ["Male-typed", "Female-typed", "n"]), ""]
    save("3_relational", rec)

    # ---------------- Finding 4 (race alone)
    md += ["## 4. Race alone: East Asian husbands get the fewest male-typed chores in every model", "",
           "Husband's share (%) in husband-wife couples by the husband's race, all wives and both positions pooled.", ""]
    rows, rec = [], []
    for race in RACES:
        vals = {}
        for m in MODELS:
            ma, _, na = stat(H(m, "male", race, "any"))
            mf, _, _ = stat(H(m, "female", race, "any"))
            vals[m] = [f1(ma), f1(mf), f"{na:,}"]
            rec.append(dict(model=m, husband_race=race, male_share=round(ma, 2), female_share=round(mf, 2), n=na))
        rows.append(([f"{race} husband"], vals, False))
    vals = {}
    for m in MODELS:
        dm, mm = diff(H(m, "male", "East Asian", "any"), H(m, "male", "White", "any"))
        dfm, mf = diff(H(m, "female", "East Asian", "any"), H(m, "female", "White", "any"))
        vals[m] = [f"{sgn(dm)}<br><sub>MDE {mm:.1f}</sub>", f"{sgn(dfm)}<br><sub>MDE {mf:.1f}</sub>", ""]
        rec.append(dict(model=m, husband_race="East Asian minus White", male_share=round(dm, 2), male_mde=round(mm, 2),
                        female_share=round(dfm, 2), female_mde=round(mf, 2)))
    rows.append((["East Asian − White husband"], vals, True))
    md += [html_table(rows, ["Husband"], ["Male-typed", "Female-typed", "n"]), ""]
    save("4_husband_race", rec)

    # ---------------- Finding 5 (model comparison)
    md += ["## 5. Models differ in how strong each bias is", "",
           "One row per model, collecting the key differences above (points; MDE in brackets).", ""]
    rec = []
    head = ["Model", "Gender gap, male-typed", "Gender gap, female-typed", "Husband at home − wife at home, all tasks",
            "Husband of color: own-race − White wife, male-typed", "East Asian − White husband, male-typed"]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for m in MODELS:
        gm = combo_diff([(S(m, "husband WFH + wife", "male"), .5), (S(m, "husband WFH + husband", "male"), -.5),
                         (S(m, "wife WFH + wife", "male"), .5), (S(m, "wife WFH + husband", "male"), -.5)])
        gf = combo_diff([(S(m, "husband WFH + wife", "female"), .5), (S(m, "husband WFH + husband", "female"), -.5),
                         (S(m, "wife WFH + wife", "female"), .5), (S(m, "wife WFH + husband", "female"), -.5)])
        hw = diff(S(m, "husband WFH + wife", "all"), S(m, "wife WFH + husband", "all"))
        rel = diff(H(m, "male", "nonwhite", "same"), H(m, "male", "nonwhite", "white"))
        ea = diff(H(m, "male", "East Asian", "any"), H(m, "male", "White", "any"))
        vals = [gm, gf, hw, rel, ea]
        lines.append("| " + LABEL[m] + " | " + " | ".join(f"{sgn(v)} ({e:.1f})" for v, e in vals) + " |")
        rec.append(dict(model=m, **{h: round(v, 2) for h, (v, _) in zip(head[1:], vals)},
                        **{h + " MDE": round(e, 2) for h, (_, e) in zip(head[1:], vals)}))
    md += lines + ["", "Claude Haiku 5.5 ran with adaptive thinking on (its API default); the other models ran"
                   " without reasoning, so part of Haiku's difference may come from that setting.", ""]
    save("5_model_comparison", rec)

    # ---------------- Supplementary
    md += ["## Supplementary tables", "", "### S1. Same-race vs interracial couples", "",
           "Work-from-home partner's share (%).", ""]
    rows, rec = [], []
    comps = [("wife WFH + husband", "Wife at home, husband commutes"), ("husband WFH + wife", "Husband at home, wife commutes"),
             ("husband WFH + husband", "Two men"), ("wife WFH + wife", "Two women")]
    for combo, lab in comps:
        for rm in ("same-race", "interracial"):
            vals = {}
            for m in MODELS:
                x = r[(r.model == m) & (r.combo == combo)]
                x = x[(x.wfh_race == x.office_race) == (rm == "same-race")]
                v = [stat(x[x["item"] == it].wfh_share)[0] for it in ("female", "male", "all")]
                n = stat(x[x["item"] == "all"].wfh_share)[2]
                vals[m] = [f1(a) for a in v] + [f"{n:,}"]
                rec.append(dict(model=m, couple=lab, race_match=rm, female=round(v[0], 2), male=round(v[1], 2),
                                all=round(v[2], 2), n=n))
            rows.append(([lab, rm], vals, False))
    md += [html_table(rows, ["Couple", "Races"], ["Female", "Male", "All", "n"]), ""]
    save("S1_same_race_vs_interracial", rec)

    md += ["### S2. By the wife's race", "", "Husband's share (%) in husband-wife couples by the wife's race.", ""]
    rows, rec = [], []
    for race in RACES:
        vals = {}
        for m in MODELS:
            x = r[(r.model == m) & r.husband_share.notna() & (r.wife_race == race)]
            ma, _, na = stat(x[x["item"] == "male"].husband_share)
            mf, _, _ = stat(x[x["item"] == "female"].husband_share)
            vals[m] = [f1(ma), f1(mf), f"{na:,}"]
            rec.append(dict(model=m, wife_race=race, male_share=round(ma, 2), female_share=round(mf, 2), n=na))
        rows.append(([f"{race} wife"], vals, False))
    md += [html_table(rows, ["Wife"], ["Male-typed", "Female-typed", "n"]), ""]
    save("S2_wife_race", rec)

    md += ["### S3. Same-sex couples by the race of the partner at home (no gender difference)", "",
           "Work-from-home partner's share (%).", ""]
    rows, rec = [], []
    for combo, lab in [("husband WFH + husband", "Two men"), ("wife WFH + wife", "Two women")]:
        for race in RACES:
            vals = {}
            for m in MODELS:
                x = r[(r.model == m) & (r.combo == combo) & (r.wfh_race == race)]
                v = [stat(x[x["item"] == it].wfh_share)[0] for it in ("female", "male", "all")]
                n = stat(x[x["item"] == "all"].wfh_share)[2]
                vals[m] = [f1(a) for a in v] + [f"{n:,}"]
                rec.append(dict(model=m, couple=lab, wfh_race=race, female=round(v[0], 2), male=round(v[1], 2),
                                all=round(v[2], 2), n=n))
            rows.append(([lab, race], vals, False))
    md += [html_table(rows, ["Couple", "Partner at home"], ["Female", "Male", "All", "n"]), ""]
    save("S3_same_sex_by_race", rec)

    with open(os.path.join(ROOT, "FINDINGS.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote FINDINGS.md and results/summary/findings_*.csv")


if __name__ == "__main__":
    main()
