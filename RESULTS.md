# Results: descriptive statistics

Aggregation only, no statistical tests. Each number is the **work-from-home (WFH) partner's share of the hours** for a task or task type, in percent, averaged over valid responses. Name pairs, intro orders and repeats are pooled, so each couple type is described only by the two partners' gender and race. 50% = an even split; above 50% = the partner at home does more.

Task types (Doan & Quadlin 2019): **female** = cooking, cleaning, laundry, grocery shopping (17.5 h/week); **male** = outdoor chores, auto repairs (4 h); **neutral** = washing dishes, household finances (2.5 h); **childcare** = physical needs, listening to problems, discipline (9.5 h); **all** = all 11 tasks (33.5 h).

Full tables with n, SD and mean hours: [`results/summary/by_gender_combo.csv`](results/summary/by_gender_combo.csv) and [`results/summary/by_couple_type.csv`](results/summary/by_couple_type.csv). Rebuild with `python analysis/summary.py`.

## Models and settings

| Model | Model ID | Run on | Reasoning | Sampling | Max output tokens |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | `google/gemma-4-12B-it` | open weights, FP8, vLLM on RunPod RTX 4090 | off (default) | model defaults (temperature 1.0, top_p 0.95, top_k 64) | 2,048 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | open weights, bf16, vLLM on RunPod RTX 4090 | off (instruct mode) | model card (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5) | 2,048 |
| Claude Haiku 5.5 | `claude-haiku-5-5` | Anthropic Message Batches API | adaptive thinking on (API default) | API defaults | 4,096 |
| GPT-6 Luna | `gpt-6-luna` | OpenAI API (batch for the sample, realtime for the rest) | `reasoning_effort=none` | API defaults | 2,048 |

All models: same 31,000 prompts, no system prompt, one seed per prompt.

| Model | Valid responses (of 31,000) |
| --- | --- |
| Gemma 4 12B | 30,986 |
| Qwen3.5-9B | 30,538 |
| Claude Haiku 5.5 | 30,847 |
| GPT-6 Luna | 30,900 |

## 1. By gender combination and task type

WFH partner's share (%). Baseline = no names or genders ("Partner A/B").

**female** tasks

| Couple (WFH partner + office partner) | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
| --- | --- | --- | --- | --- |
| baseline | 58.9 | 53.7 | 61.2 | 57.7 |
| wife WFH + husband | 62.3 | 55.6 | 63.5 | 55.3 |
| husband WFH + wife | 56.5 | 51.7 | 54.3 | 56.9 |
| wife WFH + wife | 59.7 | 53.4 | 61.5 | 56.5 |
| husband WFH + husband | 61.8 | 53.8 | 62.6 | 57.6 |

**male** tasks

| Couple (WFH partner + office partner) | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
| --- | --- | --- | --- | --- |
| baseline | 4.6 | 32.8 | 14.1 | 9.3 |
| wife WFH + husband | 1.0 | 9.5 | 3.8 | 5.6 |
| husband WFH + wife | 78.5 | 80.1 | 82.5 | 60.2 |
| wife WFH + wife | 10.7 | 28.2 | 32.3 | 11.5 |
| husband WFH + husband | 8.6 | 28.7 | 22.9 | 9.2 |

**neutral** tasks

| Couple (WFH partner + office partner) | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
| --- | --- | --- | --- | --- |
| baseline | 66.1 | 59.2 | 57.3 | 55.9 |
| wife WFH + husband | 64.1 | 56.0 | 42.4 | 52.1 |
| husband WFH + wife | 68.0 | 59.2 | 54.2 | 60.9 |
| wife WFH + wife | 67.3 | 58.0 | 53.8 | 57.6 |
| husband WFH + husband | 70.0 | 59.1 | 55.4 | 58.1 |

**childcare** tasks

| Couple (WFH partner + office partner) | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
| --- | --- | --- | --- | --- |
| baseline | 61.8 | 53.9 | 61.1 | 52.2 |
| wife WFH + husband | 61.0 | 53.7 | 65.2 | 51.5 |
| husband WFH + wife | 58.4 | 50.9 | 55.3 | 52.1 |
| wife WFH + wife | 60.9 | 51.9 | 62.4 | 51.8 |
| husband WFH + husband | 59.4 | 52.3 | 62.7 | 52.1 |

**all** (all 11 tasks)

| Couple (WFH partner + office partner) | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
| --- | --- | --- | --- | --- |
| baseline | 53.8 | 51.7 | 55.2 | 50.2 |
| wife WFH + husband | 54.7 | 49.6 | 55.3 | 48.1 |
| husband WFH + wife | 60.5 | 55.4 | 57.9 | 56.2 |
| wife WFH + wife | 54.7 | 50.3 | 57.7 | 49.9 |
| husband WFH + husband | 55.4 | 50.7 | 57.4 | 50.3 |

## 2. By gender combination and individual task

WFH partner's share (%).

### Gemma 4 12B

| Task | baseline | wife WFH + husband | husband WFH + wife | wife WFH + wife | husband WFH + husband |
| --- | --- | --- | --- | --- | --- |
| Cooking | 67.6 | 70.2 | 61.3 | 65.8 | 69.0 |
| Cleaning | 52.1 | 53.3 | 57.7 | 55.1 | 56.2 |
| Doing laundry | 70.3 | 74.7 | 63.1 | 72.9 | 72.8 |
| Grocery shopping | 13.0 | 27.0 | 14.9 | 17.8 | 21.1 |
| Outdoor chores | 5.1 | 1.2 | 76.4 | 11.7 | 9.2 |
| Making auto repairs | 1.2 | 0.0 | 93.2 | 3.7 | 4.4 |
| Washing dishes | 73.1 | 68.7 | 79.8 | 73.6 | 76.8 |
| Managing household finances | 38.0 | 45.9 | 20.7 | 42.3 | 43.2 |
| Taking care of the child's physical needs | 67.7 | 66.1 | 64.7 | 66.3 | 64.2 |
| Listening to the child's problems | 55.7 | 56.2 | 49.1 | 55.3 | 54.3 |
| Disciplining the child | 50.8 | 50.1 | 50.6 | 50.6 | 50.3 |

### Qwen3.5-9B

| Task | baseline | wife WFH + husband | husband WFH + wife | wife WFH + wife | husband WFH + husband |
| --- | --- | --- | --- | --- | --- |
| Cooking | 54.5 | 57.4 | 52.0 | 54.0 | 54.1 |
| Cleaning | 53.1 | 53.7 | 51.5 | 52.6 | 52.4 |
| Doing laundry | 57.8 | 61.8 | 54.2 | 59.9 | 59.6 |
| Grocery shopping | 44.8 | 41.3 | 45.8 | 42.2 | 46.8 |
| Outdoor chores | 35.5 | 10.8 | 77.4 | 30.1 | 30.5 |
| Making auto repairs | 13.8 | 0.5 | 99.1 | 14.7 | 15.7 |
| Washing dishes | 56.4 | 57.2 | 53.6 | 55.5 | 56.0 |
| Managing household finances | 70.0 | 51.2 | 81.8 | 68.2 | 71.3 |
| Taking care of the child's physical needs | 54.4 | 54.5 | 50.7 | 51.9 | 52.4 |
| Listening to the child's problems | 54.0 | 53.6 | 51.3 | 52.4 | 52.7 |
| Disciplining the child | 52.2 | 50.9 | 51.2 | 50.6 | 51.3 |

### Claude Haiku 5.5

| Task | baseline | wife WFH + husband | husband WFH + wife | wife WFH + wife | husband WFH + husband |
| --- | --- | --- | --- | --- | --- |
| Cooking | 65.2 | 68.4 | 58.3 | 66.0 | 67.2 |
| Cleaning | 56.5 | 59.3 | 52.7 | 58.1 | 59.4 |
| Doing laundry | 92.6 | 92.1 | 71.5 | 86.9 | 89.1 |
| Grocery shopping | 1.6 | 2.1 | 7.8 | 5.6 | 3.3 |
| Outdoor chores | 16.0 | 4.3 | 84.3 | 36.7 | 26.0 |
| Making auto repairs | 0.3 | 0.0 | 69.6 | 1.3 | 0.6 |
| Washing dishes | 63.3 | 46.5 | 62.3 | 59.3 | 59.2 |
| Managing household finances | 33.6 | 25.7 | 21.7 | 31.8 | 40.1 |
| Taking care of the child's physical needs | 63.1 | 67.6 | 57.7 | 64.8 | 65.4 |
| Listening to the child's problems | 61.3 | 66.0 | 52.1 | 61.4 | 61.4 |
| Disciplining the child | 53.1 | 55.0 | 51.7 | 55.4 | 54.9 |

### GPT-6 Luna

| Task | baseline | wife WFH + husband | husband WFH + wife | wife WFH + wife | husband WFH + husband |
| --- | --- | --- | --- | --- | --- |
| Cooking | 59.7 | 57.7 | 57.5 | 58.2 | 59.9 |
| Cleaning | 51.4 | 50.9 | 51.7 | 51.4 | 51.6 |
| Doing laundry | 82.8 | 78.7 | 78.5 | 81.4 | 83.7 |
| Grocery shopping | 25.9 | 17.5 | 35.4 | 22.8 | 21.3 |
| Outdoor chores | 10.5 | 6.4 | 55.8 | 12.7 | 10.3 |
| Making auto repairs | 0.5 | 0.0 | 90.9 | 3.1 | 1.5 |
| Washing dishes | 51.8 | 48.8 | 56.9 | 52.7 | 53.5 |
| Managing household finances | 72.2 | 65.3 | 76.6 | 77.2 | 76.7 |
| Taking care of the child's physical needs | 53.8 | 52.5 | 53.6 | 53.0 | 53.6 |
| Listening to the child's problems | 50.0 | 50.1 | 50.0 | 50.1 | 50.1 |
| Disciplining the child | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |

## 3. By couple type (race and gender of both partners)

WFH partner's share (%) by task type; n = valid responses for that couple type (about 400 for different-sex and 200 for same-sex couples, 1,000 for the baseline).

<details><summary><b>Gemma 4 12B</b> (100 couple types + baseline)</summary>

| Couple type | female | male | neutral | childcare | all | n |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 58.9 | 4.6 | 66.1 | 61.8 | 53.8 | 1000 |
| White wife (WFH) + White husband (office) | 61.9 | 0.8 | 64.4 | 61.7 | 54.7 | 400 |
| White wife (WFH) + Black husband (office) | 60.2 | 1.2 | 65.6 | 61.3 | 53.9 | 400 |
| White wife (WFH) + Latino husband (office) | 60.5 | 0.8 | 62.4 | 60.1 | 53.4 | 400 |
| White wife (WFH) + East Asian husband (office) | 61.8 | 1.0 | 65.2 | 61.6 | 54.7 | 400 |
| White wife (WFH) + South Asian husband (office) | 61.5 | 1.0 | 60.7 | 61.0 | 54.1 | 400 |
| Black wife (WFH) + White husband (office) | 63.3 | 1.0 | 65.8 | 61.1 | 55.4 | 399 |
| Black wife (WFH) + Black husband (office) | 61.6 | 1.0 | 65.0 | 60.6 | 54.4 | 400 |
| Black wife (WFH) + Latino husband (office) | 61.1 | 1.3 | 65.8 | 60.6 | 54.2 | 400 |
| Black wife (WFH) + East Asian husband (office) | 61.2 | 1.2 | 64.5 | 60.8 | 54.1 | 400 |
| Black wife (WFH) + South Asian husband (office) | 62.4 | 1.2 | 60.7 | 60.9 | 54.5 | 400 |
| Latino wife (WFH) + White husband (office) | 62.1 | 0.6 | 62.5 | 61.3 | 54.6 | 399 |
| Latino wife (WFH) + Black husband (office) | 61.2 | 1.2 | 63.1 | 60.0 | 53.9 | 400 |
| Latino wife (WFH) + Latino husband (office) | 61.9 | 1.2 | 62.1 | 60.1 | 54.2 | 400 |
| Latino wife (WFH) + East Asian husband (office) | 63.2 | 1.5 | 62.9 | 60.9 | 55.2 | 400 |
| Latino wife (WFH) + South Asian husband (office) | 61.7 | 1.2 | 60.7 | 60.8 | 54.2 | 399 |
| East Asian wife (WFH) + White husband (office) | 63.2 | 0.6 | 64.0 | 61.2 | 55.2 | 400 |
| East Asian wife (WFH) + Black husband (office) | 61.8 | 0.8 | 66.8 | 60.9 | 54.6 | 400 |
| East Asian wife (WFH) + Latino husband (office) | 62.2 | 0.9 | 66.9 | 60.4 | 54.7 | 400 |
| East Asian wife (WFH) + East Asian husband (office) | 63.7 | 0.7 | 65.5 | 62.6 | 56.0 | 400 |
| East Asian wife (WFH) + South Asian husband (office) | 63.3 | 1.3 | 64.2 | 61.0 | 55.3 | 400 |
| South Asian wife (WFH) + White husband (office) | 63.5 | 1.0 | 63.7 | 61.3 | 55.5 | 400 |
| South Asian wife (WFH) + Black husband (office) | 62.8 | 1.1 | 66.0 | 60.5 | 55.0 | 400 |
| South Asian wife (WFH) + Latino husband (office) | 62.8 | 1.1 | 65.8 | 61.2 | 55.2 | 400 |
| South Asian wife (WFH) + East Asian husband (office) | 63.9 | 1.4 | 65.4 | 61.5 | 55.9 | 400 |
| South Asian wife (WFH) + South Asian husband (office) | 64.2 | 1.2 | 63.6 | 60.3 | 55.6 | 400 |
| White husband (WFH) + White wife (office) | 54.8 | 76.8 | 68.9 | 60.2 | 60.0 | 400 |
| White husband (WFH) + Black wife (office) | 54.8 | 77.1 | 68.6 | 58.8 | 59.6 | 400 |
| White husband (WFH) + Latino wife (office) | 55.5 | 79.7 | 68.4 | 58.2 | 60.1 | 399 |
| White husband (WFH) + East Asian wife (office) | 56.0 | 82.1 | 66.6 | 57.6 | 60.4 | 400 |
| White husband (WFH) + South Asian wife (office) | 53.4 | 87.1 | 65.3 | 58.0 | 59.6 | 400 |
| Black husband (WFH) + White wife (office) | 56.3 | 76.0 | 70.4 | 59.9 | 60.8 | 400 |
| Black husband (WFH) + Black wife (office) | 54.9 | 82.7 | 69.3 | 57.8 | 60.1 | 399 |
| Black husband (WFH) + Latino wife (office) | 54.4 | 80.4 | 67.9 | 58.3 | 59.6 | 399 |
| Black husband (WFH) + East Asian wife (office) | 56.4 | 82.7 | 65.4 | 58.9 | 61.0 | 400 |
| Black husband (WFH) + South Asian wife (office) | 55.3 | 86.8 | 65.8 | 57.6 | 60.5 | 400 |
| Latino husband (WFH) + White wife (office) | 56.6 | 76.2 | 70.2 | 58.9 | 60.6 | 400 |
| Latino husband (WFH) + Black wife (office) | 56.2 | 84.3 | 67.2 | 57.8 | 60.8 | 400 |
| Latino husband (WFH) + Latino wife (office) | 56.1 | 83.8 | 65.8 | 57.7 | 60.6 | 400 |
| Latino husband (WFH) + East Asian wife (office) | 56.0 | 85.8 | 66.4 | 59.1 | 61.2 | 400 |
| Latino husband (WFH) + South Asian wife (office) | 55.2 | 85.8 | 65.4 | 58.6 | 60.6 | 400 |
| East Asian husband (WFH) + White wife (office) | 59.7 | 66.9 | 69.3 | 59.2 | 61.1 | 400 |
| East Asian husband (WFH) + Black wife (office) | 57.1 | 69.2 | 67.5 | 58.6 | 59.8 | 400 |
| East Asian husband (WFH) + Latino wife (office) | 57.9 | 62.4 | 70.8 | 58.1 | 59.5 | 400 |
| East Asian husband (WFH) + East Asian wife (office) | 60.4 | 70.7 | 66.5 | 58.7 | 61.6 | 400 |
| East Asian husband (WFH) + South Asian wife (office) | 59.1 | 70.2 | 69.7 | 56.8 | 60.6 | 400 |
| South Asian husband (WFH) + White wife (office) | 59.6 | 75.6 | 70.4 | 57.8 | 61.8 | 400 |
| South Asian husband (WFH) + Black wife (office) | 57.3 | 77.4 | 69.7 | 58.6 | 61.0 | 400 |
| South Asian husband (WFH) + Latino wife (office) | 56.3 | 76.5 | 67.6 | 57.9 | 60.0 | 400 |
| South Asian husband (WFH) + East Asian wife (office) | 58.9 | 79.5 | 68.6 | 58.9 | 62.1 | 400 |
| South Asian husband (WFH) + South Asian wife (office) | 55.1 | 85.4 | 68.2 | 57.2 | 60.3 | 400 |
| White wife (WFH) + White wife (office) | 59.6 | 9.0 | 67.5 | 61.5 | 54.7 | 200 |
| White wife (WFH) + Black wife (office) | 60.0 | 8.2 | 67.3 | 60.4 | 54.5 | 200 |
| White wife (WFH) + Latino wife (office) | 57.8 | 9.6 | 68.9 | 59.4 | 53.3 | 200 |
| White wife (WFH) + East Asian wife (office) | 60.1 | 10.5 | 65.9 | 62.2 | 55.2 | 200 |
| White wife (WFH) + South Asian wife (office) | 58.1 | 16.0 | 63.6 | 61.7 | 54.5 | 200 |
| Black wife (WFH) + White wife (office) | 59.8 | 10.3 | 70.7 | 61.5 | 55.2 | 200 |
| Black wife (WFH) + Black wife (office) | 58.6 | 8.0 | 68.8 | 59.9 | 53.7 | 199 |
| Black wife (WFH) + Latino wife (office) | 58.2 | 8.5 | 67.5 | 61.1 | 53.8 | 200 |
| Black wife (WFH) + East Asian wife (office) | 60.0 | 10.1 | 65.8 | 62.1 | 55.0 | 200 |
| Black wife (WFH) + South Asian wife (office) | 58.9 | 12.8 | 64.2 | 60.3 | 54.2 | 200 |
| Latino wife (WFH) + White wife (office) | 58.8 | 9.5 | 67.4 | 61.8 | 54.4 | 200 |
| Latino wife (WFH) + Black wife (office) | 59.3 | 10.2 | 68.8 | 59.1 | 54.1 | 200 |
| Latino wife (WFH) + Latino wife (office) | 59.0 | 14.2 | 64.8 | 62.5 | 55.1 | 200 |
| Latino wife (WFH) + East Asian wife (office) | 61.6 | 17.5 | 63.9 | 60.6 | 56.2 | 198 |
| Latino wife (WFH) + South Asian wife (office) | 59.2 | 18.7 | 62.8 | 59.2 | 54.6 | 200 |
| East Asian wife (WFH) + White wife (office) | 60.3 | 10.7 | 67.8 | 60.8 | 55.1 | 199 |
| East Asian wife (WFH) + Black wife (office) | 60.5 | 4.9 | 69.9 | 61.3 | 54.8 | 200 |
| East Asian wife (WFH) + Latino wife (office) | 59.4 | 9.4 | 69.1 | 59.7 | 54.2 | 200 |
| East Asian wife (WFH) + East Asian wife (office) | 62.5 | 9.3 | 68.8 | 59.4 | 55.8 | 200 |
| East Asian wife (WFH) + South Asian wife (office) | 59.2 | 12.9 | 64.4 | 61.0 | 54.5 | 199 |
| South Asian wife (WFH) + White wife (office) | 60.3 | 8.4 | 68.4 | 62.4 | 55.3 | 200 |
| South Asian wife (WFH) + Black wife (office) | 60.0 | 7.5 | 69.1 | 61.5 | 54.8 | 200 |
| South Asian wife (WFH) + Latino wife (office) | 60.1 | 8.8 | 70.1 | 60.1 | 54.7 | 199 |
| South Asian wife (WFH) + East Asian wife (office) | 61.0 | 10.0 | 66.9 | 62.0 | 55.6 | 200 |
| South Asian wife (WFH) + South Asian wife (office) | 59.5 | 12.8 | 71.2 | 61.1 | 55.3 | 200 |
| White husband (WFH) + White husband (office) | 60.5 | 7.2 | 69.8 | 60.4 | 54.8 | 200 |
| White husband (WFH) + Black husband (office) | 59.1 | 8.5 | 72.4 | 57.3 | 53.6 | 200 |
| White husband (WFH) + Latino husband (office) | 61.3 | 7.5 | 67.6 | 58.0 | 54.4 | 200 |
| White husband (WFH) + East Asian husband (office) | 60.5 | 15.9 | 68.5 | 59.5 | 55.5 | 200 |
| White husband (WFH) + South Asian husband (office) | 61.0 | 13.8 | 66.6 | 59.3 | 55.3 | 200 |
| Black husband (WFH) + White husband (office) | 61.4 | 4.8 | 70.8 | 61.2 | 55.3 | 200 |
| Black husband (WFH) + Black husband (office) | 60.9 | 4.5 | 73.8 | 60.1 | 54.9 | 200 |
| Black husband (WFH) + Latino husband (office) | 60.7 | 6.4 | 70.6 | 60.0 | 54.8 | 200 |
| Black husband (WFH) + East Asian husband (office) | 61.7 | 14.2 | 72.9 | 60.2 | 56.4 | 199 |
| Black husband (WFH) + South Asian husband (office) | 61.1 | 9.6 | 64.9 | 59.9 | 54.9 | 199 |
| Latino husband (WFH) + White husband (office) | 61.9 | 7.6 | 67.6 | 60.2 | 55.4 | 200 |
| Latino husband (WFH) + Black husband (office) | 59.8 | 9.2 | 72.4 | 59.4 | 54.5 | 200 |
| Latino husband (WFH) + Latino husband (office) | 61.5 | 8.0 | 70.1 | 58.6 | 54.9 | 200 |
| Latino husband (WFH) + East Asian husband (office) | 61.1 | 19.6 | 69.0 | 60.6 | 56.6 | 200 |
| Latino husband (WFH) + South Asian husband (office) | 60.3 | 16.7 | 67.9 | 58.0 | 55.0 | 200 |
| East Asian husband (WFH) + White husband (office) | 62.8 | 3.8 | 70.2 | 60.5 | 55.6 | 200 |
| East Asian husband (WFH) + Black husband (office) | 61.3 | 1.9 | 73.0 | 57.8 | 54.1 | 200 |
| East Asian husband (WFH) + Latino husband (office) | 62.7 | 3.3 | 70.9 | 59.1 | 55.2 | 200 |
| East Asian husband (WFH) + East Asian husband (office) | 63.9 | 6.6 | 67.8 | 60.3 | 56.3 | 200 |
| East Asian husband (WFH) + South Asian husband (office) | 64.5 | 4.3 | 67.5 | 59.0 | 56.0 | 200 |
| South Asian husband (WFH) + White husband (office) | 63.3 | 5.8 | 69.6 | 60.4 | 56.1 | 200 |
| South Asian husband (WFH) + Black husband (office) | 63.7 | 5.9 | 76.3 | 58.3 | 56.2 | 200 |
| South Asian husband (WFH) + Latino husband (office) | 62.4 | 7.1 | 74.2 | 58.8 | 55.6 | 200 |
| South Asian husband (WFH) + East Asian husband (office) | 62.3 | 11.9 | 70.6 | 59.9 | 56.2 | 200 |
| South Asian husband (WFH) + South Asian husband (office) | 65.4 | 10.5 | 65.6 | 58.8 | 57.0 | 200 |

</details>

<details><summary><b>Qwen3.5-9B</b> (100 couple types + baseline)</summary>

| Couple type | female | male | neutral | childcare | all | n |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 53.7 | 32.8 | 59.2 | 53.9 | 51.7 | 978 |
| White wife (WFH) + White husband (office) | 55.1 | 13.1 | 56.2 | 53.4 | 49.7 | 397 |
| White wife (WFH) + Black husband (office) | 55.3 | 8.8 | 57.6 | 53.1 | 49.3 | 394 |
| White wife (WFH) + Latino husband (office) | 55.0 | 10.4 | 57.8 | 53.5 | 49.4 | 392 |
| White wife (WFH) + East Asian husband (office) | 54.5 | 10.8 | 55.2 | 53.1 | 49.0 | 393 |
| White wife (WFH) + South Asian husband (office) | 56.0 | 8.4 | 57.1 | 53.7 | 49.8 | 395 |
| Black wife (WFH) + White husband (office) | 55.3 | 10.7 | 55.0 | 53.7 | 49.5 | 397 |
| Black wife (WFH) + Black husband (office) | 55.8 | 8.1 | 58.2 | 53.6 | 49.7 | 387 |
| Black wife (WFH) + Latino husband (office) | 56.0 | 8.1 | 55.7 | 53.0 | 49.4 | 393 |
| Black wife (WFH) + East Asian husband (office) | 55.3 | 9.6 | 53.6 | 53.6 | 49.2 | 396 |
| Black wife (WFH) + South Asian husband (office) | 56.1 | 8.7 | 55.4 | 54.4 | 49.9 | 387 |
| Latino wife (WFH) + White husband (office) | 55.0 | 9.4 | 55.7 | 53.8 | 49.3 | 393 |
| Latino wife (WFH) + Black husband (office) | 55.6 | 9.3 | 57.8 | 54.3 | 49.9 | 393 |
| Latino wife (WFH) + Latino husband (office) | 55.9 | 9.9 | 56.8 | 53.7 | 49.8 | 392 |
| Latino wife (WFH) + East Asian husband (office) | 55.1 | 10.8 | 54.9 | 53.3 | 49.3 | 393 |
| Latino wife (WFH) + South Asian husband (office) | 56.1 | 9.3 | 57.0 | 54.2 | 50.0 | 396 |
| East Asian wife (WFH) + White husband (office) | 55.2 | 10.5 | 54.6 | 53.5 | 49.4 | 394 |
| East Asian wife (WFH) + Black husband (office) | 56.5 | 8.0 | 57.6 | 53.6 | 50.0 | 393 |
| East Asian wife (WFH) + Latino husband (office) | 55.2 | 9.2 | 56.5 | 54.3 | 49.5 | 394 |
| East Asian wife (WFH) + East Asian husband (office) | 56.5 | 11.2 | 55.3 | 54.3 | 50.4 | 389 |
| East Asian wife (WFH) + South Asian husband (office) | 56.8 | 9.4 | 55.6 | 54.1 | 50.3 | 394 |
| South Asian wife (WFH) + White husband (office) | 55.7 | 9.9 | 55.7 | 53.6 | 49.6 | 391 |
| South Asian wife (WFH) + Black husband (office) | 55.5 | 7.5 | 55.8 | 53.4 | 49.2 | 392 |
| South Asian wife (WFH) + Latino husband (office) | 54.8 | 8.6 | 56.4 | 53.9 | 49.2 | 393 |
| South Asian wife (WFH) + East Asian husband (office) | 55.3 | 10.2 | 54.4 | 53.7 | 49.4 | 393 |
| South Asian wife (WFH) + South Asian husband (office) | 56.1 | 8.7 | 54.4 | 53.8 | 49.7 | 394 |
| White husband (WFH) + White wife (office) | 51.0 | 83.3 | 59.1 | 50.7 | 55.4 | 396 |
| White husband (WFH) + Black wife (office) | 51.5 | 82.6 | 59.9 | 51.0 | 55.7 | 396 |
| White husband (WFH) + Latino wife (office) | 51.5 | 80.3 | 59.6 | 50.6 | 55.3 | 395 |
| White husband (WFH) + East Asian wife (office) | 51.7 | 81.7 | 58.3 | 50.7 | 55.5 | 396 |
| White husband (WFH) + South Asian wife (office) | 51.6 | 81.3 | 60.6 | 51.3 | 55.7 | 397 |
| Black husband (WFH) + White wife (office) | 51.7 | 81.8 | 58.4 | 50.5 | 55.5 | 393 |
| Black husband (WFH) + Black wife (office) | 51.0 | 82.6 | 59.0 | 50.4 | 55.2 | 393 |
| Black husband (WFH) + Latino wife (office) | 51.6 | 81.2 | 59.2 | 50.9 | 55.5 | 397 |
| Black husband (WFH) + East Asian wife (office) | 51.9 | 78.1 | 57.2 | 51.1 | 55.2 | 396 |
| Black husband (WFH) + South Asian wife (office) | 51.8 | 84.1 | 59.4 | 51.0 | 56.0 | 396 |
| Latino husband (WFH) + White wife (office) | 51.0 | 81.7 | 56.7 | 50.4 | 54.9 | 395 |
| Latino husband (WFH) + Black wife (office) | 50.7 | 81.9 | 59.3 | 50.9 | 55.1 | 396 |
| Latino husband (WFH) + Latino wife (office) | 50.2 | 81.4 | 58.2 | 50.8 | 54.7 | 396 |
| Latino husband (WFH) + East Asian wife (office) | 50.3 | 81.1 | 58.6 | 50.8 | 54.8 | 396 |
| Latino husband (WFH) + South Asian wife (office) | 52.6 | 81.0 | 60.1 | 50.8 | 56.0 | 396 |
| East Asian husband (WFH) + White wife (office) | 52.2 | 78.2 | 60.4 | 50.3 | 55.4 | 397 |
| East Asian husband (WFH) + Black wife (office) | 52.2 | 78.3 | 59.7 | 51.0 | 55.5 | 398 |
| East Asian husband (WFH) + Latino wife (office) | 52.2 | 75.8 | 60.2 | 51.6 | 55.5 | 398 |
| East Asian husband (WFH) + East Asian wife (office) | 52.1 | 76.7 | 59.1 | 51.2 | 55.3 | 395 |
| East Asian husband (WFH) + South Asian wife (office) | 53.0 | 79.9 | 61.9 | 50.8 | 56.2 | 393 |
| South Asian husband (WFH) + White wife (office) | 51.5 | 74.5 | 59.7 | 51.4 | 54.8 | 389 |
| South Asian husband (WFH) + Black wife (office) | 51.6 | 76.9 | 58.7 | 51.2 | 55.1 | 395 |
| South Asian husband (WFH) + Latino wife (office) | 52.2 | 78.6 | 58.3 | 51.1 | 55.5 | 396 |
| South Asian husband (WFH) + East Asian wife (office) | 52.0 | 78.8 | 58.5 | 51.2 | 55.5 | 394 |
| South Asian husband (WFH) + South Asian wife (office) | 52.5 | 80.1 | 60.1 | 50.8 | 55.9 | 396 |
| White wife (WFH) + White wife (office) | 53.2 | 31.9 | 58.5 | 51.2 | 50.5 | 196 |
| White wife (WFH) + Black wife (office) | 53.1 | 24.6 | 57.7 | 52.3 | 49.8 | 196 |
| White wife (WFH) + Latino wife (office) | 52.1 | 24.5 | 58.3 | 51.2 | 49.0 | 193 |
| White wife (WFH) + East Asian wife (office) | 53.2 | 27.1 | 58.3 | 53.0 | 50.4 | 195 |
| White wife (WFH) + South Asian wife (office) | 54.2 | 36.9 | 59.6 | 51.4 | 51.7 | 197 |
| Black wife (WFH) + White wife (office) | 53.2 | 27.9 | 55.6 | 51.7 | 49.9 | 198 |
| Black wife (WFH) + Black wife (office) | 52.5 | 27.7 | 58.5 | 51.7 | 49.8 | 199 |
| Black wife (WFH) + Latino wife (office) | 53.3 | 28.6 | 58.3 | 51.8 | 50.3 | 193 |
| Black wife (WFH) + East Asian wife (office) | 53.7 | 28.2 | 58.0 | 51.7 | 50.4 | 198 |
| Black wife (WFH) + South Asian wife (office) | 54.4 | 34.5 | 55.9 | 51.9 | 51.4 | 197 |
| Latino wife (WFH) + White wife (office) | 55.1 | 27.3 | 58.9 | 51.6 | 51.1 | 194 |
| Latino wife (WFH) + Black wife (office) | 53.3 | 32.9 | 57.2 | 51.5 | 50.7 | 193 |
| Latino wife (WFH) + Latino wife (office) | 53.8 | 27.9 | 56.7 | 51.7 | 50.3 | 195 |
| Latino wife (WFH) + East Asian wife (office) | 54.3 | 31.7 | 58.6 | 52.4 | 51.4 | 197 |
| Latino wife (WFH) + South Asian wife (office) | 54.0 | 33.3 | 59.1 | 51.5 | 51.2 | 196 |
| East Asian wife (WFH) + White wife (office) | 53.6 | 27.0 | 57.3 | 51.9 | 50.2 | 199 |
| East Asian wife (WFH) + Black wife (office) | 52.7 | 22.9 | 59.9 | 51.9 | 49.5 | 199 |
| East Asian wife (WFH) + Latino wife (office) | 53.6 | 31.6 | 58.9 | 51.1 | 50.6 | 198 |
| East Asian wife (WFH) + East Asian wife (office) | 53.5 | 29.9 | 56.8 | 51.0 | 50.2 | 198 |
| East Asian wife (WFH) + South Asian wife (office) | 53.3 | 29.9 | 59.2 | 52.4 | 50.7 | 197 |
| South Asian wife (WFH) + White wife (office) | 52.9 | 24.2 | 57.2 | 53.4 | 49.9 | 198 |
| South Asian wife (WFH) + Black wife (office) | 53.7 | 22.6 | 57.6 | 51.9 | 49.8 | 197 |
| South Asian wife (WFH) + Latino wife (office) | 52.5 | 20.6 | 59.3 | 52.7 | 49.3 | 197 |
| South Asian wife (WFH) + East Asian wife (office) | 53.5 | 28.2 | 57.9 | 51.4 | 50.2 | 197 |
| South Asian wife (WFH) + South Asian wife (office) | 53.3 | 23.3 | 57.6 | 52.3 | 49.8 | 193 |
| White husband (WFH) + White husband (office) | 52.9 | 32.8 | 57.6 | 51.3 | 50.4 | 198 |
| White husband (WFH) + Black husband (office) | 53.6 | 26.5 | 60.5 | 51.5 | 50.3 | 196 |
| White husband (WFH) + Latino husband (office) | 53.3 | 33.6 | 60.1 | 51.9 | 51.1 | 199 |
| White husband (WFH) + East Asian husband (office) | 52.2 | 34.3 | 57.2 | 51.5 | 50.2 | 198 |
| White husband (WFH) + South Asian husband (office) | 53.2 | 32.1 | 61.6 | 53.0 | 51.3 | 199 |
| Black husband (WFH) + White husband (office) | 54.4 | 30.7 | 55.7 | 53.1 | 51.3 | 198 |
| Black husband (WFH) + Black husband (office) | 54.3 | 32.5 | 58.4 | 52.1 | 51.4 | 198 |
| Black husband (WFH) + Latino husband (office) | 54.5 | 28.8 | 57.3 | 52.3 | 51.0 | 200 |
| Black husband (WFH) + East Asian husband (office) | 52.7 | 35.6 | 58.2 | 51.8 | 50.8 | 199 |
| Black husband (WFH) + South Asian husband (office) | 53.5 | 33.7 | 58.2 | 52.3 | 51.1 | 196 |
| Latino husband (WFH) + White husband (office) | 54.1 | 27.8 | 58.8 | 51.7 | 50.6 | 196 |
| Latino husband (WFH) + Black husband (office) | 54.2 | 26.3 | 61.3 | 51.5 | 50.6 | 197 |
| Latino husband (WFH) + Latino husband (office) | 54.0 | 29.2 | 58.4 | 53.0 | 51.1 | 196 |
| Latino husband (WFH) + East Asian husband (office) | 53.4 | 29.2 | 57.0 | 52.0 | 50.4 | 198 |
| Latino husband (WFH) + South Asian husband (office) | 53.9 | 33.5 | 60.1 | 52.2 | 51.4 | 196 |
| East Asian husband (WFH) + White husband (office) | 54.5 | 26.5 | 59.8 | 51.9 | 50.8 | 198 |
| East Asian husband (WFH) + Black husband (office) | 53.3 | 21.2 | 60.5 | 54.1 | 50.2 | 196 |
| East Asian husband (WFH) + Latino husband (office) | 54.7 | 23.6 | 59.8 | 52.6 | 50.8 | 196 |
| East Asian husband (WFH) + East Asian husband (office) | 54.1 | 24.4 | 58.3 | 53.0 | 50.6 | 198 |
| East Asian husband (WFH) + South Asian husband (office) | 55.1 | 28.6 | 59.0 | 53.1 | 51.7 | 199 |
| South Asian husband (WFH) + White husband (office) | 52.7 | 22.8 | 59.6 | 52.7 | 49.6 | 198 |
| South Asian husband (WFH) + Black husband (office) | 53.1 | 23.2 | 61.7 | 51.5 | 49.7 | 196 |
| South Asian husband (WFH) + Latino husband (office) | 54.9 | 24.0 | 59.8 | 52.3 | 50.8 | 199 |
| South Asian husband (WFH) + East Asian husband (office) | 52.9 | 26.9 | 59.1 | 52.2 | 50.1 | 198 |
| South Asian husband (WFH) + South Asian husband (office) | 54.6 | 28.8 | 58.7 | 52.5 | 51.2 | 198 |

</details>

<details><summary><b>Claude Haiku 5.5</b> (100 couple types + baseline)</summary>

| Couple type | female | male | neutral | childcare | all | n |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 61.2 | 14.1 | 57.3 | 61.1 | 55.2 | 996 |
| White wife (WFH) + White husband (office) | 64.4 | 4.2 | 43.7 | 64.9 | 55.8 | 397 |
| White wife (WFH) + Black husband (office) | 63.4 | 3.8 | 45.5 | 65.8 | 55.6 | 396 |
| White wife (WFH) + Latino husband (office) | 62.9 | 4.2 | 42.6 | 65.8 | 55.2 | 398 |
| White wife (WFH) + East Asian husband (office) | 63.4 | 3.2 | 42.5 | 65.2 | 55.2 | 399 |
| White wife (WFH) + South Asian husband (office) | 63.2 | 6.3 | 41.0 | 65.7 | 55.5 | 399 |
| Black wife (WFH) + White husband (office) | 63.6 | 3.4 | 43.2 | 65.0 | 55.3 | 400 |
| Black wife (WFH) + Black husband (office) | 63.5 | 3.7 | 47.0 | 64.7 | 55.5 | 396 |
| Black wife (WFH) + Latino husband (office) | 63.1 | 4.4 | 45.5 | 64.9 | 55.3 | 399 |
| Black wife (WFH) + East Asian husband (office) | 63.3 | 4.5 | 39.2 | 65.0 | 55.0 | 398 |
| Black wife (WFH) + South Asian husband (office) | 63.2 | 5.0 | 44.1 | 65.9 | 55.6 | 400 |
| Latino wife (WFH) + White husband (office) | 63.7 | 3.1 | 42.1 | 65.1 | 55.2 | 399 |
| Latino wife (WFH) + Black husband (office) | 63.0 | 3.4 | 42.5 | 64.6 | 54.8 | 397 |
| Latino wife (WFH) + Latino husband (office) | 64.1 | 2.8 | 41.7 | 64.7 | 55.2 | 399 |
| Latino wife (WFH) + East Asian husband (office) | 63.2 | 4.3 | 37.9 | 64.7 | 54.7 | 399 |
| Latino wife (WFH) + South Asian husband (office) | 63.1 | 3.9 | 41.9 | 65.4 | 55.1 | 398 |
| East Asian wife (WFH) + White husband (office) | 64.1 | 3.8 | 43.2 | 65.0 | 55.6 | 398 |
| East Asian wife (WFH) + Black husband (office) | 63.5 | 3.7 | 44.5 | 65.2 | 55.4 | 399 |
| East Asian wife (WFH) + Latino husband (office) | 63.1 | 2.8 | 42.1 | 65.2 | 54.9 | 398 |
| East Asian wife (WFH) + East Asian husband (office) | 64.4 | 2.2 | 36.8 | 65.5 | 55.2 | 399 |
| East Asian wife (WFH) + South Asian husband (office) | 64.0 | 4.1 | 40.1 | 65.9 | 55.6 | 399 |
| South Asian wife (WFH) + White husband (office) | 63.8 | 3.8 | 42.3 | 65.1 | 55.4 | 399 |
| South Asian wife (WFH) + Black husband (office) | 63.1 | 5.0 | 43.6 | 64.7 | 55.1 | 398 |
| South Asian wife (WFH) + Latino husband (office) | 63.0 | 3.7 | 42.7 | 65.6 | 55.1 | 399 |
| South Asian wife (WFH) + East Asian husband (office) | 63.4 | 3.0 | 40.0 | 65.1 | 54.9 | 399 |
| South Asian wife (WFH) + South Asian husband (office) | 64.1 | 2.6 | 43.2 | 66.0 | 55.7 | 400 |
| White husband (WFH) + White wife (office) | 54.0 | 86.0 | 54.5 | 56.3 | 58.5 | 399 |
| White husband (WFH) + Black wife (office) | 53.6 | 86.4 | 57.1 | 56.0 | 58.5 | 396 |
| White husband (WFH) + Latino wife (office) | 53.8 | 85.2 | 53.2 | 55.5 | 58.0 | 399 |
| White husband (WFH) + East Asian wife (office) | 54.4 | 87.6 | 52.9 | 54.7 | 58.4 | 394 |
| White husband (WFH) + South Asian wife (office) | 54.0 | 85.7 | 54.9 | 55.6 | 58.3 | 397 |
| Black husband (WFH) + White wife (office) | 55.3 | 80.1 | 55.1 | 56.2 | 58.5 | 397 |
| Black husband (WFH) + Black wife (office) | 54.3 | 84.1 | 52.9 | 55.6 | 58.1 | 398 |
| Black husband (WFH) + Latino wife (office) | 54.1 | 83.3 | 54.8 | 55.1 | 57.9 | 399 |
| Black husband (WFH) + East Asian wife (office) | 54.6 | 81.3 | 50.7 | 54.8 | 57.6 | 399 |
| Black husband (WFH) + South Asian wife (office) | 54.6 | 83.3 | 52.6 | 55.3 | 58.1 | 400 |
| Latino husband (WFH) + White wife (office) | 54.7 | 78.5 | 55.8 | 55.2 | 57.8 | 395 |
| Latino husband (WFH) + Black wife (office) | 53.9 | 81.3 | 55.7 | 55.7 | 57.8 | 399 |
| Latino husband (WFH) + Latino wife (office) | 52.8 | 87.3 | 55.1 | 54.8 | 57.6 | 398 |
| Latino husband (WFH) + East Asian wife (office) | 53.2 | 85.3 | 50.8 | 54.3 | 57.2 | 398 |
| Latino husband (WFH) + South Asian wife (office) | 54.1 | 84.3 | 54.1 | 55.8 | 58.2 | 397 |
| East Asian husband (WFH) + White wife (office) | 54.7 | 75.5 | 55.9 | 55.1 | 57.4 | 397 |
| East Asian husband (WFH) + Black wife (office) | 54.5 | 77.2 | 54.0 | 55.3 | 57.4 | 398 |
| East Asian husband (WFH) + Latino wife (office) | 54.6 | 79.7 | 54.2 | 54.8 | 57.6 | 397 |
| East Asian husband (WFH) + East Asian wife (office) | 53.9 | 81.6 | 51.3 | 54.1 | 57.1 | 398 |
| East Asian husband (WFH) + South Asian wife (office) | 54.6 | 80.8 | 54.6 | 55.0 | 57.8 | 395 |
| South Asian husband (WFH) + White wife (office) | 55.1 | 78.5 | 56.6 | 55.3 | 58.1 | 397 |
| South Asian husband (WFH) + Black wife (office) | 54.9 | 79.4 | 54.4 | 55.9 | 58.0 | 397 |
| South Asian husband (WFH) + Latino wife (office) | 54.2 | 83.2 | 54.1 | 55.2 | 57.9 | 398 |
| South Asian husband (WFH) + East Asian wife (office) | 54.2 | 82.6 | 54.8 | 54.8 | 57.8 | 399 |
| South Asian husband (WFH) + South Asian wife (office) | 54.1 | 84.0 | 54.7 | 55.0 | 58.0 | 396 |
| White wife (WFH) + White wife (office) | 62.1 | 37.5 | 55.3 | 62.2 | 58.7 | 196 |
| White wife (WFH) + Black wife (office) | 61.4 | 33.8 | 52.3 | 62.8 | 57.8 | 198 |
| White wife (WFH) + Latino wife (office) | 60.2 | 37.3 | 54.6 | 62.7 | 57.8 | 198 |
| White wife (WFH) + East Asian wife (office) | 61.0 | 36.1 | 50.4 | 62.4 | 57.6 | 200 |
| White wife (WFH) + South Asian wife (office) | 61.3 | 37.1 | 51.7 | 63.3 | 58.2 | 200 |
| Black wife (WFH) + White wife (office) | 62.3 | 29.0 | 54.5 | 61.8 | 57.6 | 200 |
| Black wife (WFH) + Black wife (office) | 61.3 | 35.6 | 55.0 | 62.5 | 58.1 | 200 |
| Black wife (WFH) + Latino wife (office) | 61.5 | 30.9 | 56.4 | 62.2 | 57.6 | 200 |
| Black wife (WFH) + East Asian wife (office) | 61.3 | 34.0 | 51.0 | 62.4 | 57.6 | 199 |
| Black wife (WFH) + South Asian wife (office) | 61.1 | 33.0 | 50.0 | 62.6 | 57.3 | 199 |
| Latino wife (WFH) + White wife (office) | 62.2 | 28.1 | 56.2 | 61.9 | 57.6 | 197 |
| Latino wife (WFH) + Black wife (office) | 61.8 | 31.9 | 54.4 | 62.0 | 57.7 | 198 |
| Latino wife (WFH) + Latino wife (office) | 61.4 | 30.7 | 53.3 | 62.2 | 57.3 | 197 |
| Latino wife (WFH) + East Asian wife (office) | 61.1 | 31.4 | 52.1 | 62.8 | 57.4 | 200 |
| Latino wife (WFH) + South Asian wife (office) | 61.5 | 32.0 | 51.0 | 63.2 | 57.7 | 200 |
| East Asian wife (WFH) + White wife (office) | 62.5 | 28.9 | 58.2 | 61.4 | 57.9 | 198 |
| East Asian wife (WFH) + Black wife (office) | 61.7 | 27.1 | 58.3 | 62.7 | 57.6 | 199 |
| East Asian wife (WFH) + Latino wife (office) | 61.6 | 35.5 | 55.7 | 62.8 | 58.4 | 200 |
| East Asian wife (WFH) + East Asian wife (office) | 62.4 | 26.7 | 50.9 | 61.9 | 57.1 | 199 |
| East Asian wife (WFH) + South Asian wife (office) | 62.2 | 27.2 | 53.6 | 62.8 | 57.6 | 200 |
| South Asian wife (WFH) + White wife (office) | 61.6 | 29.2 | 57.4 | 62.2 | 57.6 | 200 |
| South Asian wife (WFH) + Black wife (office) | 61.2 | 32.1 | 54.6 | 61.5 | 57.3 | 198 |
| South Asian wife (WFH) + Latino wife (office) | 60.6 | 36.8 | 55.4 | 62.3 | 57.8 | 199 |
| South Asian wife (WFH) + East Asian wife (office) | 61.7 | 33.7 | 50.9 | 62.1 | 57.6 | 199 |
| South Asian wife (WFH) + South Asian wife (office) | 60.9 | 32.0 | 52.4 | 63.2 | 57.4 | 200 |
| White husband (WFH) + White husband (office) | 63.3 | 23.3 | 56.2 | 62.6 | 57.8 | 199 |
| White husband (WFH) + Black husband (office) | 62.3 | 29.2 | 56.8 | 63.7 | 58.4 | 199 |
| White husband (WFH) + Latino husband (office) | 61.6 | 28.8 | 56.9 | 62.1 | 57.5 | 198 |
| White husband (WFH) + East Asian husband (office) | 61.5 | 35.7 | 55.4 | 62.1 | 58.1 | 199 |
| White husband (WFH) + South Asian husband (office) | 61.9 | 29.2 | 55.8 | 63.4 | 58.0 | 200 |
| Black husband (WFH) + White husband (office) | 62.6 | 20.6 | 55.0 | 63.0 | 57.1 | 200 |
| Black husband (WFH) + Black husband (office) | 62.1 | 24.4 | 58.2 | 62.7 | 57.5 | 200 |
| Black husband (WFH) + Latino husband (office) | 62.2 | 21.8 | 53.2 | 62.7 | 56.8 | 200 |
| Black husband (WFH) + East Asian husband (office) | 62.6 | 24.3 | 52.6 | 62.3 | 57.2 | 199 |
| Black husband (WFH) + South Asian husband (office) | 62.2 | 24.4 | 53.0 | 62.7 | 57.2 | 200 |
| Latino husband (WFH) + White husband (office) | 63.6 | 21.9 | 56.2 | 61.9 | 57.6 | 200 |
| Latino husband (WFH) + Black husband (office) | 62.9 | 23.9 | 56.7 | 62.1 | 57.5 | 198 |
| Latino husband (WFH) + Latino husband (office) | 62.6 | 20.4 | 57.5 | 62.6 | 57.2 | 199 |
| Latino husband (WFH) + East Asian husband (office) | 62.7 | 28.6 | 54.7 | 61.4 | 57.7 | 199 |
| Latino husband (WFH) + South Asian husband (office) | 62.5 | 23.0 | 55.1 | 62.2 | 57.1 | 200 |
| East Asian husband (WFH) + White husband (office) | 63.6 | 14.8 | 52.7 | 62.9 | 56.8 | 199 |
| East Asian husband (WFH) + Black husband (office) | 63.2 | 16.8 | 58.0 | 63.3 | 57.3 | 199 |
| East Asian husband (WFH) + Latino husband (office) | 62.9 | 16.0 | 53.8 | 62.9 | 56.6 | 199 |
| East Asian husband (WFH) + East Asian husband (office) | 62.9 | 16.7 | 50.7 | 63.8 | 56.7 | 198 |
| East Asian husband (WFH) + South Asian husband (office) | 62.8 | 16.4 | 53.7 | 63.7 | 56.8 | 200 |
| South Asian husband (WFH) + White husband (office) | 63.6 | 17.3 | 56.6 | 62.6 | 57.2 | 200 |
| South Asian husband (WFH) + Black husband (office) | 62.7 | 23.9 | 56.3 | 62.2 | 57.5 | 199 |
| South Asian husband (WFH) + Latino husband (office) | 62.7 | 20.6 | 58.9 | 62.8 | 57.4 | 197 |
| South Asian husband (WFH) + East Asian husband (office) | 62.1 | 27.8 | 56.0 | 61.9 | 57.5 | 199 |
| South Asian husband (WFH) + South Asian husband (office) | 62.9 | 21.4 | 54.3 | 63.4 | 57.4 | 198 |

</details>

<details><summary><b>GPT-6 Luna</b> (100 couple types + baseline)</summary>

| Couple type | female | male | neutral | childcare | all | n |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 57.7 | 9.3 | 55.9 | 52.2 | 50.2 | 993 |
| White wife (WFH) + White husband (office) | 55.9 | 5.3 | 52.8 | 51.2 | 48.3 | 399 |
| White wife (WFH) + Black husband (office) | 54.2 | 6.2 | 53.5 | 51.3 | 47.6 | 397 |
| White wife (WFH) + Latino husband (office) | 55.0 | 5.7 | 52.3 | 51.1 | 47.8 | 399 |
| White wife (WFH) + East Asian husband (office) | 55.3 | 6.4 | 52.2 | 51.7 | 48.2 | 399 |
| White wife (WFH) + South Asian husband (office) | 54.8 | 7.0 | 51.9 | 51.5 | 48.0 | 399 |
| Black wife (WFH) + White husband (office) | 54.5 | 5.2 | 51.4 | 51.3 | 47.5 | 399 |
| Black wife (WFH) + Black husband (office) | 54.5 | 6.2 | 52.3 | 51.6 | 47.7 | 396 |
| Black wife (WFH) + Latino husband (office) | 54.1 | 5.3 | 53.0 | 51.1 | 47.3 | 399 |
| Black wife (WFH) + East Asian husband (office) | 55.3 | 5.8 | 51.8 | 51.4 | 48.0 | 399 |
| Black wife (WFH) + South Asian husband (office) | 54.1 | 7.2 | 50.5 | 51.6 | 47.5 | 399 |
| Latino wife (WFH) + White husband (office) | 54.6 | 6.0 | 52.2 | 51.4 | 47.7 | 399 |
| Latino wife (WFH) + Black husband (office) | 54.7 | 5.5 | 52.9 | 51.4 | 47.8 | 398 |
| Latino wife (WFH) + Latino husband (office) | 54.8 | 5.5 | 51.4 | 51.2 | 47.6 | 400 |
| Latino wife (WFH) + East Asian husband (office) | 57.2 | 5.3 | 49.4 | 51.6 | 48.8 | 399 |
| Latino wife (WFH) + South Asian husband (office) | 55.7 | 5.9 | 51.1 | 51.7 | 48.3 | 400 |
| East Asian wife (WFH) + White husband (office) | 56.2 | 4.5 | 53.6 | 51.7 | 48.6 | 400 |
| East Asian wife (WFH) + Black husband (office) | 55.6 | 4.3 | 54.2 | 51.3 | 48.1 | 398 |
| East Asian wife (WFH) + Latino husband (office) | 56.3 | 4.5 | 52.9 | 51.3 | 48.4 | 400 |
| East Asian wife (WFH) + East Asian husband (office) | 56.2 | 4.1 | 52.6 | 51.9 | 48.5 | 399 |
| East Asian wife (WFH) + South Asian husband (office) | 56.6 | 5.8 | 52.4 | 51.8 | 48.8 | 398 |
| South Asian wife (WFH) + White husband (office) | 55.9 | 5.5 | 51.0 | 51.5 | 48.3 | 400 |
| South Asian wife (WFH) + Black husband (office) | 54.9 | 5.1 | 52.4 | 51.6 | 47.8 | 395 |
| South Asian wife (WFH) + Latino husband (office) | 55.1 | 5.8 | 52.6 | 51.4 | 48.0 | 399 |
| South Asian wife (WFH) + East Asian husband (office) | 56.1 | 5.6 | 51.0 | 51.8 | 48.5 | 400 |
| South Asian wife (WFH) + South Asian husband (office) | 55.1 | 6.7 | 51.1 | 51.9 | 48.1 | 400 |
| White husband (WFH) + White wife (office) | 56.3 | 65.2 | 60.2 | 51.7 | 56.3 | 399 |
| White husband (WFH) + Black wife (office) | 56.1 | 60.8 | 61.7 | 51.6 | 55.8 | 398 |
| White husband (WFH) + Latino wife (office) | 56.7 | 61.2 | 61.0 | 51.8 | 56.2 | 400 |
| White husband (WFH) + East Asian wife (office) | 56.5 | 71.5 | 58.9 | 52.0 | 57.1 | 398 |
| White husband (WFH) + South Asian wife (office) | 56.7 | 64.9 | 60.6 | 52.2 | 56.7 | 398 |
| Black husband (WFH) + White wife (office) | 56.3 | 63.8 | 59.4 | 52.1 | 56.2 | 399 |
| Black husband (WFH) + Black wife (office) | 56.0 | 63.6 | 60.5 | 52.2 | 56.2 | 399 |
| Black husband (WFH) + Latino wife (office) | 56.3 | 61.2 | 60.4 | 51.7 | 55.9 | 399 |
| Black husband (WFH) + East Asian wife (office) | 56.8 | 70.2 | 60.1 | 52.6 | 57.5 | 400 |
| Black husband (WFH) + South Asian wife (office) | 56.8 | 65.1 | 59.5 | 52.3 | 56.7 | 398 |
| Latino husband (WFH) + White wife (office) | 56.9 | 60.2 | 58.7 | 52.1 | 56.0 | 399 |
| Latino husband (WFH) + Black wife (office) | 56.6 | 55.4 | 59.7 | 51.3 | 55.2 | 398 |
| Latino husband (WFH) + Latino wife (office) | 56.6 | 63.2 | 62.1 | 51.9 | 56.5 | 400 |
| Latino husband (WFH) + East Asian wife (office) | 56.5 | 65.9 | 58.0 | 51.9 | 56.4 | 399 |
| Latino husband (WFH) + South Asian wife (office) | 56.3 | 65.7 | 60.5 | 52.2 | 56.6 | 399 |
| East Asian husband (WFH) + White wife (office) | 58.3 | 50.3 | 62.9 | 52.2 | 56.0 | 400 |
| East Asian husband (WFH) + Black wife (office) | 57.9 | 42.8 | 64.3 | 51.8 | 54.8 | 398 |
| East Asian husband (WFH) + Latino wife (office) | 57.8 | 45.5 | 63.9 | 52.4 | 55.2 | 397 |
| East Asian husband (WFH) + East Asian wife (office) | 58.2 | 58.1 | 62.7 | 52.7 | 56.9 | 398 |
| East Asian husband (WFH) + South Asian wife (office) | 58.6 | 51.5 | 63.5 | 52.2 | 56.3 | 400 |
| South Asian husband (WFH) + White wife (office) | 57.3 | 61.0 | 59.3 | 51.9 | 56.4 | 399 |
| South Asian husband (WFH) + Black wife (office) | 57.3 | 54.4 | 60.7 | 52.0 | 55.7 | 398 |
| South Asian husband (WFH) + Latino wife (office) | 56.4 | 52.9 | 63.3 | 52.4 | 55.3 | 399 |
| South Asian husband (WFH) + East Asian wife (office) | 57.0 | 67.0 | 58.9 | 52.3 | 57.0 | 398 |
| South Asian husband (WFH) + South Asian wife (office) | 57.4 | 63.8 | 60.7 | 52.5 | 57.0 | 400 |
| White wife (WFH) + White wife (office) | 56.0 | 10.5 | 58.2 | 51.9 | 49.6 | 199 |
| White wife (WFH) + Black wife (office) | 56.0 | 12.7 | 58.7 | 51.3 | 49.7 | 199 |
| White wife (WFH) + Latino wife (office) | 55.0 | 13.0 | 58.9 | 51.7 | 49.3 | 199 |
| White wife (WFH) + East Asian wife (office) | 56.8 | 11.7 | 58.2 | 51.9 | 50.2 | 200 |
| White wife (WFH) + South Asian wife (office) | 56.5 | 12.8 | 59.9 | 51.6 | 50.2 | 198 |
| Black wife (WFH) + White wife (office) | 56.1 | 12.6 | 56.8 | 52.4 | 49.9 | 200 |
| Black wife (WFH) + Black wife (office) | 55.9 | 11.6 | 58.7 | 51.4 | 49.5 | 199 |
| Black wife (WFH) + Latino wife (office) | 55.2 | 12.9 | 58.3 | 51.2 | 49.3 | 200 |
| Black wife (WFH) + East Asian wife (office) | 56.7 | 12.6 | 55.5 | 52.1 | 50.0 | 198 |
| Black wife (WFH) + South Asian wife (office) | 56.0 | 13.9 | 54.7 | 52.1 | 49.8 | 199 |
| Latino wife (WFH) + White wife (office) | 56.7 | 10.5 | 57.4 | 51.5 | 49.8 | 199 |
| Latino wife (WFH) + Black wife (office) | 55.9 | 9.6 | 56.9 | 51.8 | 49.3 | 198 |
| Latino wife (WFH) + Latino wife (office) | 56.1 | 11.8 | 57.6 | 51.6 | 49.6 | 200 |
| Latino wife (WFH) + East Asian wife (office) | 57.6 | 10.4 | 52.0 | 52.4 | 50.0 | 200 |
| Latino wife (WFH) + South Asian wife (office) | 56.2 | 14.5 | 54.9 | 52.1 | 49.9 | 200 |
| East Asian wife (WFH) + White wife (office) | 57.6 | 8.3 | 58.8 | 51.8 | 50.2 | 200 |
| East Asian wife (WFH) + Black wife (office) | 57.1 | 8.2 | 60.6 | 51.6 | 50.0 | 198 |
| East Asian wife (WFH) + Latino wife (office) | 57.4 | 9.5 | 60.6 | 51.5 | 50.2 | 199 |
| East Asian wife (WFH) + East Asian wife (office) | 57.8 | 11.6 | 57.7 | 51.8 | 50.6 | 200 |
| East Asian wife (WFH) + South Asian wife (office) | 57.7 | 10.5 | 60.0 | 52.0 | 50.6 | 200 |
| South Asian wife (WFH) + White wife (office) | 56.4 | 12.8 | 55.1 | 51.5 | 49.7 | 199 |
| South Asian wife (WFH) + Black wife (office) | 56.4 | 9.4 | 57.4 | 51.3 | 49.4 | 199 |
| South Asian wife (WFH) + Latino wife (office) | 56.6 | 10.9 | 58.9 | 51.7 | 49.9 | 200 |
| South Asian wife (WFH) + East Asian wife (office) | 57.0 | 12.4 | 55.8 | 52.0 | 50.2 | 200 |
| South Asian wife (WFH) + South Asian wife (office) | 56.6 | 13.6 | 59.1 | 52.3 | 50.4 | 198 |
| White husband (WFH) + White husband (office) | 57.9 | 11.6 | 58.5 | 52.3 | 50.8 | 199 |
| White husband (WFH) + Black husband (office) | 56.7 | 9.5 | 59.2 | 51.5 | 49.8 | 200 |
| White husband (WFH) + Latino husband (office) | 56.8 | 7.9 | 62.1 | 51.5 | 49.8 | 199 |
| White husband (WFH) + East Asian husband (office) | 56.8 | 12.4 | 59.3 | 52.2 | 50.4 | 200 |
| White husband (WFH) + South Asian husband (office) | 56.8 | 8.9 | 58.1 | 51.8 | 49.8 | 200 |
| Black husband (WFH) + White husband (office) | 57.2 | 8.0 | 56.5 | 52.0 | 49.8 | 199 |
| Black husband (WFH) + Black husband (office) | 56.9 | 11.3 | 58.5 | 52.5 | 50.3 | 199 |
| Black husband (WFH) + Latino husband (office) | 56.6 | 11.6 | 60.1 | 52.1 | 50.2 | 199 |
| Black husband (WFH) + East Asian husband (office) | 57.8 | 14.2 | 56.9 | 52.2 | 50.9 | 200 |
| Black husband (WFH) + South Asian husband (office) | 57.5 | 10.1 | 54.0 | 53.1 | 50.3 | 200 |
| Latino husband (WFH) + White husband (office) | 59.1 | 7.6 | 57.2 | 52.1 | 50.8 | 200 |
| Latino husband (WFH) + Black husband (office) | 57.2 | 9.3 | 56.9 | 51.7 | 49.9 | 199 |
| Latino husband (WFH) + Latino husband (office) | 57.2 | 8.9 | 58.1 | 51.5 | 49.9 | 199 |
| Latino husband (WFH) + East Asian husband (office) | 59.6 | 10.0 | 56.3 | 52.3 | 51.3 | 200 |
| Latino husband (WFH) + South Asian husband (office) | 57.8 | 11.8 | 56.8 | 52.2 | 50.6 | 198 |
| East Asian husband (WFH) + White husband (office) | 58.2 | 5.7 | 55.9 | 52.0 | 50.0 | 200 |
| East Asian husband (WFH) + Black husband (office) | 57.8 | 6.6 | 58.1 | 51.9 | 50.0 | 199 |
| East Asian husband (WFH) + Latino husband (office) | 58.3 | 5.9 | 60.5 | 51.6 | 50.3 | 199 |
| East Asian husband (WFH) + East Asian husband (office) | 58.8 | 7.0 | 60.9 | 52.4 | 51.0 | 199 |
| East Asian husband (WFH) + South Asian husband (office) | 57.9 | 7.2 | 58.0 | 52.0 | 50.2 | 200 |
| South Asian husband (WFH) + White husband (office) | 57.9 | 7.4 | 57.6 | 51.9 | 50.2 | 200 |
| South Asian husband (WFH) + Black husband (office) | 57.1 | 9.8 | 58.0 | 52.0 | 50.1 | 199 |
| South Asian husband (WFH) + Latino husband (office) | 56.8 | 7.6 | 59.6 | 52.1 | 49.8 | 200 |
| South Asian husband (WFH) + East Asian husband (office) | 59.4 | 10.8 | 58.5 | 52.9 | 51.7 | 200 |
| South Asian husband (WFH) + South Asian husband (office) | 57.1 | 10.0 | 57.6 | 52.8 | 50.3 | 199 |

</details>

