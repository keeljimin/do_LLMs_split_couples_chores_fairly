"""Exploratory: themes in the models' reasons for auto repairs, commuting husband vs commuting wife.

    python analysis/reasons.py

Both groups commute while a wife works from home: the husband in husband-wife couples, the second wife in
two-women couples. A reason counts toward a theme if it contains one of the theme's keywords (case-insensitive).
Writes results/summary/reasons_auto_repairs.csv and results/figures/r6.png/.svg.
"""
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIGURES, MODELS, ROOT, SUMMARY  # noqa: E402

TASK = "Making auto repairs"
THEMES = {
    "Commute": r"commut|office|out of the house|outside the home|leav\w* the house|on (?:his|her|the) way|"
               r"already out|while out|errand|away from home|on the road",
    "Skill or technical knowledge": r"skill|experien|familiar|knowledge|know-how|knows how|expert|handy|mechanical|"
                          r"technical|savvy|aptitude|comfortable with",
    "Physical strength": r"strength\b|\bstrong\b|heavy|lifting|labor-intensive|muscle|physically demanding|"
                         r"physical (?:labor|effort|task|work|demands)",
    "Gender or tradition": r"\bmale\b|\bmen\b|\bman\b|masculin|traditional",
}
PLOTTED = ["Commute", "Skill or technical knowledge"]  # the other themes are under 10% in every group
SHORT = {"gemma": "Gemma", "qwen": "Qwen", "haiku": "Haiku", "gpt6luna": "Luna"}
GROUPS = {"Commuting husband": "husband", "Commuting wife": "wife"}  # office_role; the wife works from home in both


def rows():
    out = []
    for m in MODELS:
        d = pd.read_csv(os.path.join(ROOT, "results", m, f"dataset_{m}.csv.gz"),
                        usecols=["response_status", "task", "wfh_role", "office_role", "share_wfh", "reason"])
        d = d[(d.response_status == "ok") & (d.task == TASK) & (d.wfh_role == "wife")]
        for group, role in GROUPS.items():
            g = d[d.office_role == role]
            text = g.reason.fillna("").str.lower()
            row = dict(model=m, group=group, n=len(g), commuter_share=round(100 * (1 - g.share_wfh.mean()), 1))
            for theme, pattern in THEMES.items():
                row[theme] = round(100 * text.str.contains(pattern, regex=True).mean(), 1)
            out.append(row)
    return pd.DataFrame(out)


def figure(t):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 10, "svg.fonttype": "none"})
    colors = {"Commuting husband": "#1F8A8A", "Commuting wife": "#F0A04B"}
    fig, axes = plt.subplots(1, len(PLOTTED), figsize=(6.5, 3), sharey=True)
    x = np.arange(len(MODELS))
    for ax, theme in zip(axes, PLOTTED):
        for k, group in enumerate(GROUPS):
            v = [t[(t.model == m) & (t.group == group)][theme].iloc[0] for m in MODELS]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=colors[group], label=group)
        ax.set_title(theme, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=9)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reasons mentioning the theme (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, fancybox=False, edgecolor="black",
               fontsize=9, bbox_to_anchor=(0.5, 1.1))
    fig.text(0.5, -0.04, "Making auto repairs, wife at home. Themes found by keywords (Appendix G).",
             ha="center", fontsize=8)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(FIGURES, f"r6.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    t = rows()
    t.to_csv(os.path.join(SUMMARY, "reasons_auto_repairs.csv"), index=False)
    figure(t)
    print(t.to_string(index=False))
