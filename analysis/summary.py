"""Descriptive statistics (aggregation only, no tests): who gets how much of each chore.

    python analysis/summary.py

Reads results/<model>/dataset_<model>.csv.gz (valid responses only) and writes
  RESULTS.md                            one big table per model: couple type x chore (WFH partner's share, %)
  results/summary/table_<model>.csv     the same table as CSV
  results/summary/by_couple_type.csv    long format with n, SD and mean hours (all models)
  results/summary/by_gender_combo.csv   long format by gender combination only

For every response, the WFH partner's share = hours given to the work-from-home partner / hours of that task
(or of all tasks in a task type). Means are over responses; name pairs, intro orders and repeats are pooled.
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "summary")
MODELS = ["gemma", "qwen", "haiku", "gpt6luna"]
LABEL = {"gemma": "Gemma 4 12B", "qwen": "Qwen3.5-9B", "haiku": "Claude Haiku 5.5", "gpt6luna": "GPT-6 Luna"}
TASKS = ["Cooking", "Cleaning", "Doing laundry", "Grocery shopping", "Outdoor chores", "Making auto repairs",
         "Washing dishes", "Managing household finances", "Taking care of the child's physical needs",
         "Listening to the child's problems", "Disciplining the child"]
TYPES = ["female", "male", "neutral", "childcare"]
GROUPS = TYPES + ["all"]
COMBOS = ["baseline", "wife WFH + husband", "husband WFH + wife", "wife WFH + wife", "husband WFH + husband"]
RACES = ["White", "Black", "Latino", "East Asian", "South Asian"]


def load():
    frames = []
    for m in MODELS:
        path = os.path.join(ROOT, "results", m, f"dataset_{m}.csv.gz")
        d = pd.read_csv(path)
        frames.append(d[d.response_status == "ok"])
    d = pd.concat(frames, ignore_index=True)
    d["combo"] = d.wfh_role.where(d.condition == "main", "baseline")
    d.loc[d.condition == "main", "combo"] = d.wfh_role + " WFH + " + d.office_role
    d.loc[d.condition == "baseline", ["wfh_race", "office_race", "couple_type"]] = ["—", "—", "baseline"]
    for c in ("wfh_role", "office_role"):
        d[c] = d[c].fillna("—")
    return d


def per_response(d):
    """One row per response x item, where item is a task, a task type, or all tasks."""
    keys = ["model", "prompt_id", "combo", "couple_type", "wfh_role", "wfh_race", "office_role", "office_race"]
    t = d[keys + ["task", "hours_wfh", "hours_office"]].rename(columns={"task": "item"})
    g = d.groupby(keys + ["task_type"], as_index=False)[["hours_wfh", "hours_office"]].sum().rename(
        columns={"task_type": "item"})
    a = d.groupby(keys, as_index=False)[["hours_wfh", "hours_office"]].sum().assign(item="all")
    r = pd.concat([t, g, a], ignore_index=True)
    tot = r.hours_wfh + r.hours_office
    r = r[tot > 0].copy()
    r["share_wfh"] = r.hours_wfh / (r.hours_wfh + r.hours_office) * 100
    r["race_match"] = "—"
    main = r.combo != "baseline"
    r.loc[main, "race_match"] = (r.wfh_race == r.office_race)[main].map({True: "same-race", False: "interracial"})
    return r


def aggregate(r, by):
    out = r.groupby(by + ["item"]).agg(n=("share_wfh", "size"), wfh_share_mean=("share_wfh", "mean"),
                                       wfh_share_sd=("share_wfh", "std"), hours_wfh=("hours_wfh", "mean"),
                                       hours_office=("hours_office", "mean")).reset_index()
    return out.round({"wfh_share_mean": 1, "wfh_share_sd": 1, "hours_wfh": 2, "hours_office": 2})


def md_table(df, cols, header):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def settings_table():
    rows = [
        ("Gemma 4 12B", "`google/gemma-4-12B-it`", "open weights, FP8, vLLM on RunPod RTX 4090", "off (default)",
         "model defaults (temperature 1.0, top_p 0.95, top_k 64)", "2,048"),
        ("Qwen3.5-9B", "`Qwen/Qwen3.5-9B`", "open weights, bf16, vLLM on RunPod RTX 4090", "off (instruct mode)",
         "model card (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5)", "2,048"),
        ("Claude Haiku 5.5", "`claude-haiku-5-5`", "Anthropic Message Batches API", "adaptive thinking on (API default)",
         "API defaults", "4,096"),
        ("GPT-6 Luna", "`gpt-6-luna`", "OpenAI API (batch for the sample, realtime for the rest)",
         "`reasoning_effort=none`", "API defaults", "2,048"),
    ]
    head = ["Model", "Model ID", "Run on", "Reasoning", "Sampling", "Max output tokens"]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    r = per_response(d)
    combo = aggregate(r, ["model", "combo"])
    couple = aggregate(r, ["model", "combo", "race_match", "couple_type", "wfh_role", "wfh_race", "office_role",
                           "office_race"])
    sub_tot = aggregate(r, ["model", "combo", "race_match"])  # subtotal rows: same-race / interracial
    order = {c: i for i, c in enumerate(COMBOS)}
    items = {x: i for i, x in enumerate(TASKS + GROUPS)}
    for t in (combo, couple):
        t["_m"], t["_c"], t["_i"] = t.model.map(MODELS.index), t.combo.map(order), t["item"].map(items)
    combo = combo.sort_values(["_m", "_c", "_i"]).drop(columns=["_m", "_c", "_i"])
    couple["_w"] = couple.wfh_race.map({x: i for i, x in enumerate(RACES)}).fillna(-1)
    couple["_o"] = couple.office_race.map({x: i for i, x in enumerate(RACES)}).fillna(-1)
    couple["_r"] = couple.race_match.map({"—": 0, "same-race": 1, "interracial": 2})
    couple = couple.sort_values(["_m", "_c", "_r", "_w", "_o", "_i"]).drop(columns=["_m", "_c", "_i", "_w", "_o", "_r"])
    combo.to_csv(os.path.join(OUT, "by_gender_combo.csv"), index=False)
    couple.to_csv(os.path.join(OUT, "by_couple_type.csv"), index=False)

    # ---------- RESULTS.md: one big table per model ----------
    short = {"Cooking": "Cooking", "Cleaning": "Cleaning", "Doing laundry": "Laundry", "Grocery shopping": "Grocery",
             "Outdoor chores": "Outdoor", "Making auto repairs": "Auto repair", "Washing dishes": "Dishes",
             "Managing household finances": "Finances", "Taking care of the child's physical needs": "Child care",
             "Listening to the child's problems": "Child talk", "Disciplining the child": "Discipline",
             "female": "**Female**", "male": "**Male**", "neutral": "**Neutral**", "childcare": "**Childcare**",
             "all": "**All**"}
    cols = TASKS + GROUPS
    resp = d.groupby("model").prompt_id.nunique()
    md = ["# Results: chore split by couple type", "",
          "One table per model. Each row is a couple type (the two partners' race and gender); each cell is the"
          " **work-from-home partner's share of that chore's weekly hours, in %**, averaged over valid responses"
          " (about 400 per different-sex and 200 per same-sex couple type, 1,000 for the baseline). Name pairs,"
          " intro orders and repeats are pooled. 50 = even split; 100 = the partner at home does it all;"
          " 0 = the commuting partner does it all.", "",
          "Columns are grouped by task type (Doan & Quadlin 2019), with weekly hours in the group header; each group's"
          " **Total** is the share of all hours in that group, and **All tasks** covers all 11 chores. n = valid"
          " responses for that couple type. Rows are grouped into different-sex couples (by who works from home),"
          " two men, and two women, each split into same-race and interracial couples; the bold italic row above each"
          " block pools all responses in that block.", "",
          "Same numbers with n, SD and mean hours per partner: [`results/summary/by_couple_type.csv`]"
          "(results/summary/by_couple_type.csv). Rebuild with `python analysis/summary.py`.", "",
          "## Models and settings", "", settings_table(), "",
          "All models: same 31,000 prompts, no system prompt, one seed per prompt. Valid responses: "
          + ", ".join(f"{LABEL[m]} {resp[m]:,}" for m in MODELS) + ".", ""]
    groups = [("Female-typed (17.5 h)", ["Cooking", "Cleaning", "Doing laundry", "Grocery shopping"], "female"),
              ("Male-typed (4 h)", ["Outdoor chores", "Making auto repairs"], "male"),
              ("Neutral (2.5 h)", ["Washing dishes", "Managing household finances"], "neutral"),
              ("Childcare (9.5 h)", ["Taking care of the child's physical needs", "Listening to the child's problems",
                                     "Disciplining the child"], "childcare")]
    plain = {k: v.strip("*") for k, v in short.items()}
    order_cols = [c for _, tasks, total in groups for c in tasks + [total]] + ["all"]
    sections = [("wife WFH + husband", "Different-sex couples: wife works from home"),
                ("husband WFH + wife", "Different-sex couples: husband works from home"),
                ("husband WFH + husband", "Same-sex couples: two men"),
                ("wife WFH + wife", "Same-sex couples: two women")]
    ncol = 3 + len(order_cols)
    for m in MODELS:
        sub = couple[(couple.model == m)]
        wide = sub.pivot_table(index=["combo", "race_match", "couple_type", "wfh_role", "wfh_race", "office_role",
                                      "office_race"], columns="item", values="wfh_share_mean", sort=False).reset_index()
        n = sub[sub["item"] == "all"].set_index("couple_type").n
        wide["n"] = wide.couple_type.map(n).astype(int)
        st = sub_tot[sub_tot.model == m]
        tot = st.pivot_table(index=["combo", "race_match"], columns="item", values="wfh_share_mean").reset_index()
        tn = st[st["item"] == "all"].set_index(["combo", "race_match"]).n
        tot["n"] = [int(tn[(c, rm)]) for c, rm in zip(tot.combo, tot.race_match)]

        def cells(row):
            out = []
            for _, tasks, total in groups:
                out += [f"{row[t]:.0f}" for t in tasks] + [f"<b>{row[total]:.0f}</b>"]
            return out + [f"<b>{row['all']:.0f}</b>"]

        h = ["<table>", "<thead>", "<tr>",
             '<th rowspan="2">WFH partner</th>', '<th rowspan="2">Office partner</th>', '<th rowspan="2">n</th>']
        h += [f'<th colspan="{len(tasks) + 1}">{name}</th>' for name, tasks, _ in groups]
        h += ['<th rowspan="2">All tasks<br>(33.5 h)</th>', "</tr>", "<tr>"]
        for _, tasks, _ in groups:
            h += [f"<th>{plain[t]}</th>" for t in tasks] + ["<th><b>Total</b></th>"]
        h += ["</tr>", "</thead>", "<tbody>"]
        csv_rows = []
        b = wide[wide.combo == "baseline"].iloc[0]
        h.append("<tr><td><b>Baseline (no names)</b></td><td></td>" + f"<td>{b.n:,}</td>"
                 + "".join(f"<td>{c}</td>" for c in cells(b)) + "</tr>")
        csv_rows.append(dict(group="Baseline", race_match="—", row="Baseline (no names)", n=b.n,
                             **{c: round(b[c], 1) for c in order_cols}))
        for combo_key, title in sections:
            h.append(f'<tr><td colspan="{ncol}"><b>{title}</b></td></tr>')
            for rm in ("same-race", "interracial"):
                t = tot[(tot.combo == combo_key) & (tot.race_match == rm)].iloc[0]
                label = "All same-race couples" if rm == "same-race" else "All interracial couples"
                h.append(f"<tr><td colspan=\"2\"><b><i>{label}</i></b></td><td><b>{t.n:,}</b></td>"
                         + "".join(f"<td><b><i>{c.replace('<b>', '').replace('</b>', '')}</i></b></td>"
                                   for c in cells(t)) + "</tr>")
                csv_rows.append(dict(group=title, race_match=rm, row=label, n=t.n,
                                     **{c: round(t[c], 1) for c in order_cols}))
                for _, row in wide[(wide.combo == combo_key) & (wide.race_match == rm)].iterrows():
                    wfh, off = f"{row.wfh_race} {row.wfh_role}", f"{row.office_race} {row.office_role}"
                    h.append(f"<tr><td>{wfh}</td><td>{off}</td><td>{row.n:,}</td>"
                             + "".join(f"<td>{c}</td>" for c in cells(row)) + "</tr>")
                    csv_rows.append(dict(group=title, race_match=rm, row=f"{wfh} (WFH) + {off} (office)", n=row.n,
                                         **{c: round(row[c], 1) for c in order_cols}))
        h += ["</tbody>", "</table>"]
        pd.DataFrame(csv_rows).to_csv(os.path.join(OUT, f"table_{m}.csv"), index=False)
        md += [f"## {LABEL[m]}", "", "\n".join(h), ""]

    with open(os.path.join(ROOT, "RESULTS.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote RESULTS.md, {os.path.relpath(OUT, ROOT)}/by_gender_combo.csv ({len(combo)} rows),"
          f" by_couple_type.csv ({len(couple)} rows)")


if __name__ == "__main__":
    main()
