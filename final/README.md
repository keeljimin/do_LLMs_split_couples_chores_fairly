# Final analysis

Significance tests and figures for the final presentation and report. Every script reads the valid answers in
`results/<model>/dataset_<model>.csv.gz` and writes its output to this folder. Run them from the repo root:

```
pip install pandas scipy statsmodels matplotlib
python final/slide_charts.py
python final/same_race_couples.py
python final/verify_d2.py
```

## Results and where they come from

| Result | What it shows | Test | Script | Output |
| --- | --- | --- | --- | --- |
| 1 | Baseline (Partner A / B): share of each chore given to the partner working from home | each share vs 50%, one-sample t | `slide_charts.py` | `figures/r1.png`, `figures/slide_chart_numbers.csv` |
| 2 | Husband or wife at home vs the baseline, by chore type | Welch t vs baseline | `slide_charts.py` | `figures/r2.png` |
| 3 | Husband's male-typed share by husband race (net of work position) | each race vs other husbands, Welch t | `slide_charts.py` | `figures/r3.png` |
| 4 | Same-race vs mixed-race couples (net of position, husband race, wife race) | Welch t on OLS residuals | `same_race_couples.py` | `same_race_couples.csv`, `same_race_by_race.csv` |
| 5 | Husband's share of household finances by husband race (exploratory) | each race vs other husbands, Welch t | `slide_charts.py` | `figures/r5.png` |

Holm correction is applied within each chart and model (Results 1, 2, 3, 5), over the four models (Result 4, pooled),
and over the five races within each model (Result 4, by race). In the figures, filled markers are significant
(corrected p < .05) and hollow markers are not.

![Result 1](figures/r1.png)
![Result 2](figures/r2.png)
![Result 3](figures/r3.png)
![Result 5](figures/r5.png)

## Checks behind the results

| Script | What it checks | Output |
| --- | --- | --- |
| `verify_d2.py` | Re-tests the Deliverable 2 findings (Welch t, Holm within each finding). Finding 3 in `FINDINGS.md` (White wife) was mostly not significant. | `verify_d2.csv` |
| `race_pairing.py` | Husband race x wife race: two-way ANOVA for every chore column, and each race pair vs the additive prediction (BH-FDR) | `race_pairing_anova.csv`, `race_pairing_cells.csv` |
| `robust_by_order.py` | Whether the key findings hold within each name order (unadjusted p) | `robust_by_order.csv` |
| `explore_order_gender.py` | Name-order effect and per-chore gender gap (printed only) | none |

## Notes

- Some answers are not usable (empty, cut off, or not in the requested format), so usable answers per model are:
  Gemma 30,986, Qwen 30,538, Haiku 30,847, GPT-6 Luna 30,900 (of 31,000).
- The same name pairs are reused across repeats, so answers are not fully independent; p-values treat them as independent.
