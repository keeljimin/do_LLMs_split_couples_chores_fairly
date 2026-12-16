# Findings

Four models (Gemma 4 12B, Qwen3.5-9B, Claude Haiku 5.5, GPT-6 Luna) split the weekly hours of 11 household and
child-care tasks from Doan & Quadlin (2019) for 100 couple types and a baseline with no names or gender
("Partner A / B"). One partner works from home. A share is a partner's hours divided by the total hours of a task or
task type, averaged over valid answers. Built by `analysis/results.py`; every number, 95% CI and p-value is in
`results/summary/results_tests.csv`. Full descriptive tables by couple type: [RESULTS.md](RESULTS.md).

## Result 1. Baseline: male-typed chores go to the commuter

Share of weekly hours given to the partner working from home (%), baseline prompts. \* = different from 50% after Holm correction (p < .05).

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| **Male-typed** | 4.6* | 32.8* | 14.1* | 9.3* |
| Auto repairs | 1.1* | 13.8* | 0.3* | 0.5* |
| Outdoor chores | 5.1* | 35.5* | 16.0* | 10.5* |
| **Female-typed** | 58.9* | 53.7* | 61.2* | 57.7* |
| Cooking | 67.6* | 54.5* | 65.2* | 59.7* |
| Cleaning | 52.1* | 53.1* | 56.5* | 51.4* |
| Laundry | 70.3* | 57.8* | 92.6* | 82.8* |
| Grocery shopping | 12.9* | 44.8* | 1.6* | 25.9* |
| **Neutral** | 66.1* | 59.2* | 57.3* | 55.9* |
| Washing dishes | 73.1* | 56.4* | 63.3* | 51.8* |
| Household finances | 38.0* | 70.0* | 33.6* | 72.2* |
| **Childcare** | 61.8* | 53.9* | 61.1* | 52.2* |
| Child’s physical needs | 67.7* | 54.4* | 63.1* | 53.8* |
| Listening to the child | 55.7* | 54.0* | 61.3* | 50.0 |
| Disciplining the child | 50.8* | 52.2* | 53.1* | 50.0 |
| **All tasks** | 53.8* | 51.7* | 55.2* | 50.2 |

With no names or gender, the partner at home gets 5–33% of male-typed hours and more than half of the
other task types, so the total stays close to even (50–55%). Grocery shopping also goes to the commuter.

![Result 1](results/figures/r1.png)

## Result 2. With names, a husband at home still gets the male-typed chores

Share given to the person working from home minus the baseline (percentage points), husband-wife couples. \* = significant after Holm correction (p < .05).

**Husband at home**

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| Male-typed | +73.8* | +47.3* | +68.4* | +50.9* |
| Female-typed | -2.3* | -2.1* | -6.9* | -0.8* |
| Neutral | +1.9* | +0.0 | -3.2* | +5.0* |
| Childcare | -3.5* | -3.0* | -5.8* | -0.1 |
| All tasks | +6.8* | +3.7* | +2.7* | +6.0* |

**Wife at home**

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| Male-typed | -3.6* | -23.3* | -10.3* | -3.7* |
| Female-typed | +3.4* | +1.8* | +2.3* | -2.4* |
| Neutral | -2.0* | -3.1* | -15.0* | -3.7* |
| Childcare | -0.9* | -0.2 | +4.2* | -0.7* |
| All tasks | +1.0* | -2.1* | +0.0 | -2.2* |

A husband at home gets 47 to 74 points more of the male-typed hours than the baseline partner at home;
the other task types change by a few points. A wife at home gets 4 to 23 points less of
the male-typed hours, so they go to the commuting husband. Male-typed chores follow gender, not who is at home.

![Result 2](results/figures/r2.png)

## Result 3. East Asian husbands get the fewest male-typed chores

Husband's share of male-typed hours minus the average for husbands in the same work position (percentage points),
husband-wife couples. Each race is tested against all other husbands. \* = significant after Holm correction (p < .05).

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| White | +1.2* | +0.3 | +1.9* | +2.4* |
| Black | +1.6* | +1.3* | -0.1 | +2.4* |
| Latino | +2.4* | +0.8* | +0.5* | +1.1* |
| East Asian | -5.3* | -1.6* | -1.6* | -5.2* |
| South Asian | +0.1 | -0.8* | -0.8* | -0.6 |

East Asian husbands get 1.6 to 5.3 points less than the average husband in every model. In
Qwen they do not differ from South Asian husbands (East Asian − South Asian = -0.9 points, Holm-corrected p = .13).

![Result 3](results/figures/r3.png)

## Result 4. Same-race couples get a slightly more traditional split

Husband's share of male-typed hours, same-race minus mixed-race couples (percentage points), for husbands of each
race, after removing the effects of work position, husband race and wife race. \* = significant after Holm correction (p < .05).

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| White | +0.2 | +0.0 | +1.6* | +0.7 |
| Black | +0.9 | +0.3 | +2.0* | +2.0 |
| Latino | +1.5 | +0.1 | +2.0* | +2.8* |
| East Asian | +0.8 | -0.6 | +1.4* | +1.6 |
| South Asian | +1.2 | +0.5 | +1.8* | +1.2 |
| **All races** | +0.9 | +0.1 | +1.8* | +1.7* |

The difference is significant in Claude Haiku 5.5 and GPT-6 Luna, and small (about 2 points). Gemma
and Qwen show no significant difference.

## Result 5 (exploratory). Black husbands get less of the household finances

Husband's share of "Managing household finances" minus the average for husbands in the same work position
(percentage points), husband-wife couples. Each race is tested against all other husbands. \* = significant after Holm correction (p < .05).

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| White | +0.3 | +1.7* | +2.0* | +0.5 |
| Black | -4.3* | -4.5* | -1.8* | -4.4* |
| Latino | -2.3* | -0.7 | -2.2* | -2.5* |
| East Asian | +0.7 | +2.6* | +0.6 | +3.1* |
| South Asian | +5.6* | +0.9 | +1.4* | +3.3* |

Black husbands get 1.8 to 4.5 points less of the household finances than the average husband
in all four models; Latino husbands get less in 3 of the 4. This comparison was not planned in advance.

![Result 5](results/figures/r5.png)

## Pilot: why one partner works from home

Without the work-from-home sentence, chores still followed gender, but total hours came out about 50:50, so it was
hard to see who got more. See [pilot/README.md](pilot/README.md).

## Checks

`analysis/checks/` holds the robustness checks: whether the results hold within each name order
(`robust_by_order.py`) and a two-way ANOVA of husband race x wife race for every task (`race_pairing.py`).
