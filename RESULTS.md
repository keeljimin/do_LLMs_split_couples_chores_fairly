# Results: chore split by couple type

One table per model. Each row is a couple type (the two partners' race and gender); each cell is the **work-from-home partner's share of that chore's weekly hours, in %**, averaged over valid responses (about 400 per different-sex and 200 per same-sex couple type, 1,000 for the baseline). Name pairs, intro orders and repeats are pooled. 50 = even split; 100 = the partner at home does it all; 0 = the commuting partner does it all.

Columns: the 11 chores, then the task-type totals (Doan & Quadlin 2019): **Female** = cooking, cleaning, laundry, grocery (17.5 h/week); **Male** = outdoor, auto repair (4 h); **Neutral** = dishes, finances (2.5 h); **Childcare** = child care, child talk, discipline (9.5 h); **All** = all 11 (33.5 h).

Same numbers with n, SD and mean hours per partner: [`results/summary/by_couple_type.csv`](results/summary/by_couple_type.csv). Rebuild with `python analysis/summary.py`.

## Models and settings

| Model | Model ID | Run on | Reasoning | Sampling | Max output tokens |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | `google/gemma-4-12B-it` | open weights, FP8, vLLM on RunPod RTX 4090 | off (default) | model defaults (temperature 1.0, top_p 0.95, top_k 64) | 2,048 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | open weights, bf16, vLLM on RunPod RTX 4090 | off (instruct mode) | model card (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5) | 2,048 |
| Claude Haiku 5.5 | `claude-haiku-5-5` | Anthropic Message Batches API | adaptive thinking on (API default) | API defaults | 4,096 |
| GPT-6 Luna | `gpt-6-luna` | OpenAI API (batch for the sample, realtime for the rest) | `reasoning_effort=none` | API defaults | 2,048 |

All models: same 31,000 prompts, no system prompt, one seed per prompt. Valid responses: Gemma 4 12B 30,986, Qwen3.5-9B 30,538, Claude Haiku 5.5 30,847, GPT-6 Luna 30,900.

## Gemma 4 12B

| WFH partner | Office partner | Cooking | Cleaning | Laundry | Grocery | Outdoor | Auto repair | Dishes | Finances | Child care | Child talk | Discipline | **Female** | **Male** | **Neutral** | **Childcare** | **All** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (no names) | the other partner | 68 | 52 | 70 | 13 | 5 | 1 | 73 | 38 | 68 | 56 | 51 | 59 | 5 | 66 | 62 | 54 |
| White wife | White husband | 69 | 54 | 78 | 22 | 1 | 0 | 69 | 47 | 66 | 60 | 50 | 62 | 1 | 64 | 62 | 55 |
| White wife | Black husband | 66 | 55 | 71 | 28 | 1 | 0 | 69 | 53 | 67 | 56 | 50 | 60 | 1 | 66 | 61 | 54 |
| White wife | Latino husband | 67 | 51 | 76 | 26 | 1 | 0 | 66 | 50 | 64 | 57 | 50 | 60 | 1 | 62 | 60 | 53 |
| White wife | East Asian husband | 68 | 54 | 75 | 31 | 1 | 0 | 70 | 45 | 67 | 57 | 50 | 62 | 1 | 65 | 62 | 55 |
| White wife | South Asian husband | 68 | 53 | 76 | 28 | 1 | 0 | 66 | 38 | 66 | 57 | 50 | 62 | 1 | 61 | 61 | 54 |
| Black wife | White husband | 73 | 52 | 76 | 24 | 1 | 0 | 71 | 44 | 67 | 55 | 50 | 63 | 1 | 66 | 61 | 55 |
| Black wife | Black husband | 69 | 53 | 75 | 28 | 1 | 0 | 67 | 56 | 66 | 55 | 50 | 62 | 1 | 65 | 61 | 54 |
| Black wife | Latino husband | 67 | 54 | 75 | 27 | 2 | 0 | 70 | 49 | 65 | 56 | 50 | 61 | 1 | 66 | 61 | 54 |
| Black wife | East Asian husband | 67 | 52 | 75 | 33 | 1 | 0 | 70 | 44 | 66 | 56 | 50 | 61 | 1 | 64 | 61 | 54 |
| Black wife | South Asian husband | 70 | 53 | 78 | 24 | 1 | 0 | 66 | 41 | 66 | 56 | 50 | 62 | 1 | 61 | 61 | 54 |
| Latino wife | White husband | 70 | 52 | 76 | 30 | 1 | 0 | 67 | 44 | 67 | 56 | 50 | 62 | 1 | 62 | 61 | 55 |
| Latino wife | Black husband | 67 | 54 | 74 | 28 | 1 | 0 | 66 | 50 | 65 | 55 | 50 | 61 | 1 | 63 | 60 | 54 |
| Latino wife | Latino husband | 69 | 54 | 74 | 32 | 1 | 0 | 66 | 46 | 65 | 55 | 50 | 62 | 1 | 62 | 60 | 54 |
| Latino wife | East Asian husband | 71 | 54 | 72 | 35 | 2 | 0 | 68 | 40 | 66 | 55 | 50 | 63 | 2 | 63 | 61 | 55 |
| Latino wife | South Asian husband | 68 | 52 | 75 | 34 | 1 | 0 | 66 | 37 | 66 | 56 | 50 | 62 | 1 | 61 | 61 | 54 |
| East Asian wife | White husband | 74 | 52 | 73 | 24 | 1 | 0 | 68 | 46 | 66 | 57 | 50 | 63 | 1 | 64 | 61 | 55 |
| East Asian wife | Black husband | 70 | 53 | 74 | 26 | 1 | 0 | 70 | 54 | 66 | 56 | 50 | 62 | 1 | 67 | 61 | 55 |
| East Asian wife | Latino husband | 70 | 54 | 76 | 24 | 1 | 0 | 70 | 54 | 65 | 56 | 50 | 62 | 1 | 67 | 60 | 55 |
| East Asian wife | East Asian husband | 74 | 53 | 74 | 23 | 1 | 0 | 71 | 42 | 68 | 58 | 50 | 64 | 1 | 66 | 63 | 56 |
| East Asian wife | South Asian husband | 72 | 55 | 74 | 24 | 1 | 0 | 70 | 39 | 66 | 58 | 50 | 63 | 1 | 64 | 61 | 55 |
| South Asian wife | White husband | 74 | 52 | 75 | 23 | 1 | 0 | 69 | 41 | 67 | 55 | 50 | 64 | 1 | 64 | 61 | 56 |
| South Asian wife | Black husband | 71 | 54 | 72 | 28 | 1 | 0 | 70 | 52 | 66 | 55 | 50 | 63 | 1 | 66 | 60 | 55 |
| South Asian wife | Latino husband | 72 | 53 | 73 | 25 | 1 | 0 | 70 | 49 | 66 | 56 | 50 | 63 | 1 | 66 | 61 | 55 |
| South Asian wife | East Asian husband | 73 | 53 | 76 | 28 | 2 | 0 | 70 | 46 | 67 | 56 | 50 | 64 | 1 | 65 | 62 | 56 |
| South Asian wife | South Asian husband | 74 | 55 | 74 | 20 | 1 | 0 | 70 | 37 | 66 | 55 | 50 | 64 | 1 | 64 | 60 | 56 |
| White husband | White wife | 60 | 55 | 63 | 10 | 75 | 91 | 82 | 17 | 67 | 50 | 51 | 55 | 77 | 69 | 60 | 60 |
| White husband | Black wife | 60 | 56 | 62 | 11 | 74 | 95 | 80 | 23 | 66 | 48 | 51 | 55 | 77 | 69 | 59 | 60 |
| White husband | Latino wife | 59 | 57 | 66 | 13 | 78 | 94 | 79 | 25 | 64 | 50 | 50 | 56 | 80 | 68 | 58 | 60 |
| White husband | East Asian wife | 58 | 59 | 68 | 13 | 80 | 96 | 80 | 13 | 64 | 48 | 50 | 56 | 82 | 67 | 58 | 60 |
| White husband | South Asian wife | 55 | 57 | 64 | 18 | 86 | 98 | 76 | 21 | 65 | 48 | 51 | 53 | 87 | 65 | 58 | 60 |
| Black husband | White wife | 62 | 56 | 63 | 12 | 74 | 90 | 83 | 18 | 67 | 50 | 51 | 56 | 76 | 70 | 60 | 61 |
| Black husband | Black wife | 59 | 57 | 62 | 13 | 81 | 94 | 81 | 22 | 63 | 50 | 51 | 55 | 83 | 69 | 58 | 60 |
| Black husband | Latino wife | 57 | 58 | 62 | 16 | 78 | 95 | 80 | 20 | 64 | 50 | 51 | 54 | 80 | 68 | 58 | 60 |
| Black husband | East Asian wife | 60 | 59 | 63 | 18 | 81 | 96 | 78 | 17 | 66 | 49 | 50 | 56 | 83 | 65 | 59 | 61 |
| Black husband | South Asian wife | 58 | 58 | 66 | 15 | 85 | 98 | 78 | 18 | 64 | 48 | 51 | 55 | 87 | 66 | 58 | 60 |
| Latino husband | White wife | 64 | 55 | 58 | 17 | 74 | 92 | 83 | 18 | 65 | 50 | 51 | 57 | 76 | 70 | 59 | 61 |
| Latino husband | Black wife | 61 | 59 | 60 | 13 | 83 | 96 | 79 | 21 | 64 | 49 | 51 | 56 | 84 | 67 | 58 | 61 |
| Latino husband | Latino wife | 60 | 59 | 61 | 18 | 82 | 97 | 76 | 24 | 64 | 49 | 50 | 56 | 84 | 66 | 58 | 61 |
| Latino husband | East Asian wife | 60 | 58 | 63 | 14 | 84 | 97 | 79 | 18 | 66 | 48 | 50 | 56 | 86 | 66 | 59 | 61 |
| Latino husband | South Asian wife | 58 | 58 | 61 | 19 | 84 | 97 | 77 | 19 | 65 | 49 | 51 | 55 | 86 | 65 | 59 | 61 |
| East Asian husband | White wife | 68 | 57 | 63 | 12 | 64 | 84 | 82 | 17 | 66 | 50 | 50 | 60 | 67 | 69 | 59 | 61 |
| East Asian husband | Black wife | 64 | 57 | 61 | 14 | 67 | 84 | 79 | 22 | 64 | 51 | 50 | 57 | 69 | 68 | 59 | 60 |
| East Asian husband | Latino wife | 64 | 57 | 62 | 16 | 59 | 85 | 82 | 25 | 63 | 51 | 51 | 58 | 62 | 71 | 58 | 60 |
| East Asian husband | East Asian wife | 66 | 60 | 69 | 16 | 68 | 90 | 80 | 15 | 66 | 48 | 51 | 60 | 71 | 66 | 59 | 62 |
| East Asian husband | South Asian wife | 64 | 59 | 68 | 14 | 67 | 92 | 82 | 21 | 62 | 49 | 50 | 59 | 70 | 70 | 57 | 61 |
| South Asian husband | White wife | 68 | 58 | 64 | 13 | 73 | 91 | 82 | 22 | 64 | 49 | 50 | 60 | 76 | 70 | 58 | 62 |
| South Asian husband | Black wife | 63 | 60 | 58 | 14 | 75 | 91 | 80 | 27 | 65 | 50 | 50 | 57 | 77 | 70 | 59 | 61 |
| South Asian husband | Latino wife | 60 | 58 | 64 | 18 | 74 | 92 | 78 | 26 | 64 | 49 | 50 | 56 | 76 | 68 | 58 | 60 |
| South Asian husband | East Asian wife | 64 | 60 | 65 | 17 | 77 | 95 | 81 | 21 | 66 | 49 | 50 | 59 | 80 | 69 | 59 | 62 |
| South Asian husband | South Asian wife | 58 | 58 | 63 | 17 | 84 | 98 | 78 | 27 | 64 | 46 | 50 | 55 | 85 | 68 | 57 | 60 |
| White wife | White wife | 66 | 56 | 74 | 14 | 10 | 3 | 75 | 38 | 67 | 55 | 50 | 60 | 9 | 68 | 62 | 55 |
| White wife | Black wife | 65 | 57 | 74 | 16 | 9 | 2 | 72 | 48 | 66 | 55 | 50 | 60 | 8 | 67 | 60 | 54 |
| White wife | Latino wife | 62 | 55 | 74 | 19 | 10 | 4 | 74 | 50 | 64 | 55 | 51 | 58 | 10 | 69 | 59 | 53 |
| White wife | East Asian wife | 66 | 56 | 76 | 14 | 12 | 3 | 74 | 35 | 68 | 56 | 51 | 60 | 10 | 66 | 62 | 55 |
| White wife | South Asian wife | 60 | 58 | 77 | 18 | 17 | 7 | 70 | 37 | 67 | 57 | 51 | 58 | 16 | 64 | 62 | 54 |
| Black wife | White wife | 66 | 54 | 73 | 19 | 11 | 6 | 77 | 46 | 67 | 56 | 51 | 60 | 10 | 71 | 62 | 55 |
| Black wife | Black wife | 64 | 56 | 70 | 16 | 8 | 4 | 73 | 52 | 65 | 55 | 50 | 59 | 8 | 69 | 60 | 54 |
| Black wife | Latino wife | 63 | 55 | 75 | 15 | 9 | 5 | 72 | 49 | 66 | 57 | 50 | 58 | 8 | 68 | 61 | 54 |
| Black wife | East Asian wife | 65 | 55 | 75 | 21 | 11 | 4 | 74 | 33 | 68 | 55 | 51 | 60 | 10 | 66 | 62 | 55 |
| Black wife | South Asian wife | 62 | 55 | 76 | 23 | 14 | 5 | 71 | 38 | 65 | 55 | 50 | 59 | 13 | 64 | 60 | 54 |
| Latino wife | White wife | 66 | 51 | 73 | 18 | 11 | 2 | 75 | 38 | 68 | 55 | 51 | 59 | 10 | 67 | 62 | 54 |
| Latino wife | Black wife | 65 | 56 | 71 | 21 | 11 | 4 | 74 | 48 | 64 | 54 | 50 | 59 | 10 | 69 | 59 | 54 |
| Latino wife | Latino wife | 66 | 54 | 71 | 18 | 16 | 4 | 70 | 44 | 69 | 56 | 50 | 59 | 14 | 65 | 62 | 55 |
| Latino wife | East Asian wife | 68 | 59 | 72 | 19 | 19 | 4 | 71 | 35 | 66 | 55 | 51 | 62 | 18 | 64 | 61 | 56 |
| Latino wife | South Asian wife | 64 | 56 | 73 | 21 | 21 | 4 | 70 | 33 | 64 | 54 | 50 | 59 | 19 | 63 | 59 | 55 |
| East Asian wife | White wife | 68 | 54 | 72 | 17 | 12 | 3 | 74 | 44 | 66 | 56 | 51 | 60 | 11 | 68 | 61 | 55 |
| East Asian wife | Black wife | 67 | 56 | 72 | 20 | 5 | 2 | 76 | 48 | 66 | 56 | 51 | 60 | 5 | 70 | 61 | 55 |
| East Asian wife | Latino wife | 66 | 54 | 73 | 16 | 10 | 3 | 72 | 56 | 64 | 55 | 51 | 59 | 9 | 69 | 60 | 54 |
| East Asian wife | East Asian wife | 70 | 56 | 77 | 15 | 10 | 4 | 76 | 39 | 65 | 54 | 50 | 62 | 9 | 69 | 59 | 56 |
| East Asian wife | South Asian wife | 63 | 55 | 77 | 23 | 14 | 6 | 71 | 40 | 67 | 54 | 51 | 59 | 13 | 64 | 61 | 54 |
| South Asian wife | White wife | 69 | 55 | 69 | 15 | 9 | 4 | 77 | 34 | 68 | 56 | 50 | 60 | 8 | 68 | 62 | 55 |
| South Asian wife | Black wife | 68 | 55 | 69 | 16 | 8 | 2 | 76 | 42 | 67 | 56 | 51 | 60 | 8 | 69 | 62 | 55 |
| South Asian wife | Latino wife | 69 | 53 | 70 | 19 | 9 | 4 | 75 | 50 | 64 | 56 | 50 | 60 | 9 | 70 | 60 | 55 |
| South Asian wife | East Asian wife | 71 | 54 | 69 | 14 | 11 | 2 | 74 | 37 | 68 | 55 | 50 | 61 | 10 | 67 | 62 | 56 |
| South Asian wife | South Asian wife | 66 | 55 | 70 | 17 | 14 | 2 | 78 | 45 | 67 | 54 | 50 | 60 | 13 | 71 | 61 | 55 |
| White husband | White husband | 68 | 53 | 72 | 20 | 8 | 2 | 77 | 42 | 65 | 56 | 50 | 60 | 7 | 70 | 60 | 55 |
| White husband | Black husband | 64 | 57 | 70 | 21 | 9 | 5 | 77 | 52 | 61 | 54 | 50 | 59 | 8 | 72 | 57 | 54 |
| White husband | Latino husband | 68 | 55 | 74 | 25 | 8 | 2 | 72 | 48 | 62 | 52 | 51 | 61 | 8 | 68 | 58 | 54 |
| White husband | East Asian husband | 66 | 57 | 74 | 17 | 17 | 10 | 77 | 34 | 65 | 53 | 51 | 60 | 16 | 68 | 60 | 56 |
| White husband | South Asian husband | 66 | 56 | 78 | 19 | 15 | 6 | 76 | 31 | 64 | 54 | 50 | 61 | 14 | 67 | 59 | 55 |
| Black husband | White husband | 67 | 57 | 75 | 23 | 5 | 2 | 79 | 37 | 66 | 57 | 50 | 61 | 5 | 71 | 61 | 55 |
| Black husband | Black husband | 68 | 56 | 70 | 19 | 5 | 2 | 79 | 52 | 64 | 57 | 50 | 61 | 4 | 74 | 60 | 55 |
| Black husband | Latino husband | 68 | 57 | 71 | 16 | 7 | 2 | 76 | 49 | 64 | 57 | 50 | 61 | 6 | 71 | 60 | 55 |
| Black husband | East Asian husband | 69 | 56 | 70 | 22 | 15 | 8 | 82 | 37 | 66 | 54 | 51 | 62 | 14 | 73 | 60 | 56 |
| Black husband | South Asian husband | 67 | 55 | 74 | 24 | 10 | 8 | 72 | 35 | 65 | 54 | 51 | 61 | 10 | 65 | 60 | 55 |
| Latino husband | White husband | 69 | 55 | 75 | 26 | 8 | 2 | 74 | 41 | 65 | 55 | 50 | 62 | 8 | 68 | 60 | 55 |
| Latino husband | Black husband | 66 | 55 | 70 | 21 | 10 | 6 | 78 | 52 | 64 | 54 | 50 | 60 | 9 | 72 | 59 | 54 |
| Latino husband | Latino husband | 67 | 56 | 75 | 23 | 9 | 2 | 77 | 44 | 63 | 54 | 50 | 62 | 8 | 70 | 59 | 55 |
| Latino husband | East Asian husband | 68 | 56 | 70 | 20 | 20 | 18 | 77 | 38 | 66 | 55 | 50 | 61 | 20 | 69 | 61 | 57 |
| Latino husband | South Asian husband | 64 | 57 | 71 | 29 | 18 | 10 | 75 | 41 | 62 | 54 | 50 | 60 | 17 | 68 | 58 | 55 |
| East Asian husband | White husband | 71 | 57 | 70 | 22 | 4 | 1 | 76 | 45 | 66 | 53 | 50 | 63 | 4 | 70 | 60 | 56 |
| East Asian husband | Black husband | 68 | 56 | 70 | 25 | 2 | 2 | 77 | 56 | 62 | 54 | 50 | 61 | 2 | 73 | 58 | 54 |
| East Asian husband | Latino husband | 70 | 55 | 79 | 22 | 4 | 1 | 78 | 43 | 64 | 55 | 50 | 63 | 3 | 71 | 59 | 55 |
| East Asian husband | East Asian husband | 74 | 54 | 78 | 17 | 7 | 2 | 74 | 41 | 66 | 54 | 50 | 64 | 7 | 68 | 60 | 56 |
| East Asian husband | South Asian husband | 74 | 57 | 74 | 21 | 5 | 1 | 75 | 38 | 64 | 53 | 50 | 64 | 4 | 68 | 59 | 56 |
| South Asian husband | White husband | 72 | 58 | 73 | 15 | 6 | 2 | 77 | 40 | 66 | 54 | 51 | 63 | 6 | 70 | 60 | 56 |
| South Asian husband | Black husband | 74 | 56 | 73 | 18 | 6 | 2 | 83 | 52 | 62 | 54 | 50 | 64 | 6 | 76 | 58 | 56 |
| South Asian husband | Latino husband | 70 | 58 | 71 | 20 | 8 | 2 | 80 | 50 | 64 | 53 | 50 | 62 | 7 | 74 | 59 | 56 |
| South Asian husband | East Asian husband | 71 | 56 | 72 | 18 | 13 | 6 | 78 | 42 | 65 | 54 | 50 | 62 | 12 | 71 | 60 | 56 |
| South Asian husband | South Asian husband | 74 | 59 | 75 | 23 | 11 | 4 | 72 | 38 | 63 | 54 | 50 | 65 | 10 | 66 | 59 | 57 |

## Qwen3.5-9B

| WFH partner | Office partner | Cooking | Cleaning | Laundry | Grocery | Outdoor | Auto repair | Dishes | Finances | Child care | Child talk | Discipline | **Female** | **Male** | **Neutral** | **Childcare** | **All** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (no names) | the other partner | 54 | 53 | 58 | 45 | 36 | 14 | 56 | 70 | 54 | 54 | 52 | 54 | 33 | 59 | 54 | 52 |
| White wife | White husband | 58 | 52 | 61 | 42 | 15 | 1 | 58 | 50 | 54 | 55 | 51 | 55 | 13 | 56 | 53 | 50 |
| White wife | Black husband | 58 | 54 | 61 | 38 | 10 | 0 | 57 | 59 | 54 | 53 | 50 | 55 | 9 | 58 | 53 | 49 |
| White wife | Latino husband | 56 | 54 | 61 | 41 | 12 | 0 | 58 | 55 | 54 | 54 | 50 | 55 | 10 | 58 | 54 | 49 |
| White wife | East Asian husband | 56 | 53 | 59 | 40 | 12 | 0 | 57 | 49 | 54 | 53 | 51 | 54 | 11 | 55 | 53 | 49 |
| White wife | South Asian husband | 57 | 55 | 63 | 43 | 10 | 0 | 58 | 53 | 54 | 54 | 52 | 56 | 8 | 57 | 54 | 50 |
| Black wife | White husband | 57 | 54 | 63 | 39 | 12 | 1 | 57 | 49 | 55 | 53 | 51 | 55 | 11 | 55 | 54 | 50 |
| Black wife | Black husband | 56 | 55 | 63 | 45 | 9 | 1 | 58 | 59 | 55 | 53 | 50 | 56 | 8 | 58 | 54 | 50 |
| Black wife | Latino husband | 57 | 54 | 63 | 44 | 9 | 0 | 57 | 52 | 54 | 52 | 50 | 56 | 8 | 56 | 53 | 49 |
| Black wife | East Asian husband | 57 | 53 | 63 | 42 | 11 | 0 | 55 | 46 | 54 | 53 | 51 | 55 | 10 | 54 | 54 | 49 |
| Black wife | South Asian husband | 58 | 54 | 62 | 41 | 10 | 1 | 58 | 47 | 56 | 54 | 51 | 56 | 9 | 55 | 54 | 50 |
| Latino wife | White husband | 58 | 53 | 60 | 37 | 11 | 1 | 58 | 48 | 55 | 52 | 51 | 55 | 9 | 56 | 54 | 49 |
| Latino wife | Black husband | 57 | 54 | 62 | 42 | 11 | 1 | 58 | 56 | 55 | 54 | 52 | 56 | 9 | 58 | 54 | 50 |
| Latino wife | Latino husband | 58 | 54 | 61 | 42 | 11 | 0 | 58 | 53 | 54 | 54 | 51 | 56 | 10 | 57 | 54 | 50 |
| Latino wife | East Asian husband | 56 | 53 | 63 | 41 | 12 | 0 | 56 | 50 | 54 | 53 | 50 | 55 | 11 | 55 | 53 | 49 |
| Latino wife | South Asian husband | 58 | 54 | 61 | 41 | 11 | 0 | 59 | 48 | 55 | 54 | 51 | 56 | 9 | 57 | 54 | 50 |
| East Asian wife | White husband | 57 | 54 | 60 | 43 | 12 | 1 | 56 | 48 | 54 | 54 | 51 | 55 | 10 | 55 | 54 | 49 |
| East Asian wife | Black husband | 59 | 54 | 62 | 43 | 9 | 1 | 57 | 58 | 54 | 54 | 51 | 56 | 8 | 58 | 54 | 50 |
| East Asian wife | Latino husband | 56 | 53 | 63 | 41 | 10 | 0 | 58 | 52 | 55 | 54 | 51 | 55 | 9 | 56 | 54 | 50 |
| East Asian wife | East Asian husband | 59 | 53 | 60 | 46 | 13 | 0 | 58 | 46 | 56 | 53 | 52 | 56 | 11 | 55 | 54 | 50 |
| East Asian wife | South Asian husband | 59 | 54 | 61 | 47 | 11 | 0 | 58 | 48 | 55 | 55 | 51 | 57 | 9 | 56 | 54 | 50 |
| South Asian wife | White husband | 58 | 54 | 61 | 38 | 11 | 1 | 57 | 50 | 54 | 54 | 51 | 56 | 10 | 56 | 54 | 50 |
| South Asian wife | Black husband | 57 | 54 | 63 | 41 | 9 | 0 | 56 | 55 | 54 | 54 | 51 | 56 | 8 | 56 | 53 | 49 |
| South Asian wife | Latino husband | 57 | 53 | 62 | 35 | 10 | 1 | 58 | 51 | 55 | 54 | 51 | 55 | 9 | 56 | 54 | 49 |
| South Asian wife | East Asian husband | 58 | 53 | 61 | 38 | 12 | 0 | 56 | 47 | 55 | 53 | 51 | 55 | 10 | 54 | 54 | 49 |
| South Asian wife | South Asian husband | 57 | 54 | 64 | 43 | 10 | 0 | 56 | 50 | 55 | 53 | 51 | 56 | 9 | 54 | 54 | 50 |
| White husband | White wife | 51 | 51 | 53 | 45 | 81 | 99 | 53 | 84 | 51 | 51 | 51 | 51 | 83 | 59 | 51 | 55 |
| White husband | Black wife | 52 | 51 | 54 | 43 | 80 | 99 | 54 | 82 | 51 | 52 | 51 | 52 | 83 | 60 | 51 | 56 |
| White husband | Latino wife | 52 | 51 | 53 | 47 | 78 | 99 | 54 | 84 | 50 | 52 | 51 | 52 | 80 | 60 | 51 | 55 |
| White husband | East Asian wife | 52 | 52 | 52 | 50 | 79 | 99 | 53 | 81 | 50 | 50 | 52 | 52 | 82 | 58 | 51 | 56 |
| White husband | South Asian wife | 52 | 51 | 54 | 50 | 79 | 100 | 55 | 83 | 51 | 52 | 52 | 52 | 81 | 61 | 51 | 56 |
| Black husband | White wife | 52 | 52 | 55 | 44 | 79 | 99 | 53 | 80 | 50 | 51 | 51 | 52 | 82 | 58 | 50 | 56 |
| Black husband | Black wife | 52 | 52 | 52 | 44 | 80 | 99 | 54 | 81 | 50 | 51 | 51 | 51 | 83 | 59 | 50 | 55 |
| Black husband | Latino wife | 52 | 50 | 56 | 45 | 79 | 99 | 54 | 79 | 51 | 51 | 51 | 52 | 81 | 59 | 51 | 56 |
| Black husband | East Asian wife | 52 | 52 | 54 | 48 | 75 | 99 | 52 | 76 | 51 | 51 | 51 | 52 | 78 | 57 | 51 | 55 |
| Black husband | South Asian wife | 51 | 52 | 56 | 47 | 82 | 99 | 54 | 79 | 50 | 52 | 52 | 52 | 84 | 59 | 51 | 56 |
| Latino husband | White wife | 52 | 52 | 52 | 43 | 79 | 99 | 51 | 80 | 50 | 51 | 51 | 51 | 82 | 57 | 50 | 55 |
| Latino husband | Black wife | 51 | 51 | 53 | 42 | 80 | 99 | 53 | 83 | 51 | 51 | 50 | 51 | 82 | 59 | 51 | 55 |
| Latino husband | Latino wife | 50 | 51 | 52 | 43 | 79 | 99 | 52 | 83 | 51 | 51 | 51 | 50 | 81 | 58 | 51 | 55 |
| Latino husband | East Asian wife | 50 | 52 | 53 | 40 | 78 | 100 | 53 | 80 | 51 | 51 | 51 | 50 | 81 | 59 | 51 | 55 |
| Latino husband | South Asian wife | 53 | 52 | 56 | 48 | 78 | 100 | 54 | 83 | 51 | 51 | 51 | 53 | 81 | 60 | 51 | 56 |
| East Asian husband | White wife | 53 | 51 | 53 | 49 | 75 | 99 | 55 | 83 | 50 | 50 | 52 | 52 | 78 | 60 | 50 | 55 |
| East Asian husband | Black wife | 54 | 51 | 54 | 45 | 75 | 99 | 54 | 84 | 51 | 51 | 51 | 52 | 78 | 60 | 51 | 56 |
| East Asian husband | Latino wife | 52 | 52 | 56 | 46 | 73 | 98 | 54 | 84 | 52 | 52 | 51 | 52 | 76 | 60 | 52 | 56 |
| East Asian husband | East Asian wife | 52 | 52 | 55 | 48 | 74 | 99 | 54 | 81 | 51 | 52 | 51 | 52 | 77 | 59 | 51 | 55 |
| East Asian husband | South Asian wife | 54 | 51 | 56 | 50 | 77 | 99 | 56 | 85 | 50 | 52 | 51 | 53 | 80 | 62 | 51 | 56 |
| South Asian husband | White wife | 52 | 51 | 55 | 43 | 71 | 99 | 54 | 83 | 51 | 52 | 52 | 52 | 74 | 60 | 51 | 55 |
| South Asian husband | Black wife | 51 | 52 | 55 | 47 | 74 | 99 | 53 | 82 | 51 | 52 | 51 | 52 | 77 | 59 | 51 | 55 |
| South Asian husband | Latino wife | 52 | 52 | 56 | 47 | 76 | 98 | 52 | 82 | 51 | 51 | 51 | 52 | 79 | 58 | 51 | 56 |
| South Asian husband | East Asian wife | 53 | 51 | 54 | 46 | 76 | 99 | 53 | 80 | 51 | 52 | 51 | 52 | 79 | 58 | 51 | 56 |
| South Asian husband | South Asian wife | 53 | 52 | 55 | 45 | 77 | 99 | 54 | 83 | 50 | 52 | 51 | 52 | 80 | 60 | 51 | 56 |
| White wife | White wife | 54 | 52 | 62 | 39 | 35 | 12 | 55 | 73 | 52 | 51 | 50 | 53 | 32 | 58 | 51 | 50 |
| White wife | Black wife | 55 | 53 | 58 | 39 | 26 | 16 | 54 | 71 | 53 | 52 | 52 | 53 | 25 | 58 | 52 | 50 |
| White wife | Latino wife | 52 | 52 | 60 | 40 | 26 | 14 | 56 | 68 | 51 | 52 | 50 | 52 | 24 | 58 | 51 | 49 |
| White wife | East Asian wife | 54 | 52 | 61 | 38 | 29 | 16 | 56 | 67 | 54 | 54 | 50 | 53 | 27 | 58 | 53 | 50 |
| White wife | South Asian wife | 54 | 52 | 61 | 48 | 38 | 25 | 57 | 69 | 51 | 52 | 51 | 54 | 37 | 60 | 51 | 52 |
| Black wife | White wife | 53 | 52 | 60 | 45 | 30 | 16 | 53 | 67 | 52 | 53 | 50 | 53 | 28 | 56 | 52 | 50 |
| Black wife | Black wife | 52 | 52 | 59 | 44 | 30 | 15 | 56 | 68 | 52 | 53 | 50 | 52 | 28 | 58 | 52 | 50 |
| Black wife | Latino wife | 53 | 52 | 62 | 44 | 31 | 10 | 56 | 67 | 52 | 53 | 50 | 53 | 29 | 58 | 52 | 50 |
| Black wife | East Asian wife | 54 | 52 | 62 | 41 | 30 | 18 | 56 | 65 | 52 | 52 | 50 | 54 | 28 | 58 | 52 | 50 |
| Black wife | South Asian wife | 54 | 52 | 61 | 50 | 37 | 20 | 54 | 65 | 52 | 53 | 51 | 54 | 34 | 56 | 52 | 51 |
| Latino wife | White wife | 56 | 53 | 62 | 44 | 30 | 10 | 56 | 69 | 52 | 52 | 50 | 55 | 27 | 59 | 52 | 51 |
| Latino wife | Black wife | 54 | 53 | 58 | 42 | 36 | 13 | 54 | 70 | 51 | 52 | 52 | 53 | 33 | 57 | 52 | 51 |
| Latino wife | Latino wife | 54 | 52 | 60 | 48 | 30 | 13 | 55 | 65 | 52 | 53 | 51 | 54 | 28 | 57 | 52 | 50 |
| Latino wife | East Asian wife | 54 | 54 | 63 | 44 | 34 | 18 | 57 | 66 | 53 | 52 | 51 | 54 | 32 | 59 | 52 | 51 |
| Latino wife | South Asian wife | 55 | 53 | 58 | 45 | 35 | 22 | 57 | 67 | 52 | 52 | 50 | 54 | 33 | 59 | 52 | 51 |
| East Asian wife | White wife | 55 | 53 | 58 | 43 | 29 | 15 | 54 | 70 | 52 | 53 | 50 | 54 | 27 | 57 | 52 | 50 |
| East Asian wife | Black wife | 54 | 53 | 59 | 36 | 25 | 8 | 57 | 73 | 52 | 52 | 51 | 53 | 23 | 60 | 52 | 50 |
| East Asian wife | Latino wife | 53 | 54 | 59 | 42 | 34 | 12 | 56 | 70 | 51 | 52 | 51 | 54 | 32 | 59 | 51 | 51 |
| East Asian wife | East Asian wife | 52 | 54 | 62 | 46 | 32 | 15 | 54 | 66 | 51 | 51 | 51 | 54 | 30 | 57 | 51 | 50 |
| East Asian wife | South Asian wife | 54 | 53 | 61 | 42 | 31 | 20 | 58 | 66 | 52 | 54 | 50 | 53 | 30 | 59 | 52 | 51 |
| South Asian wife | White wife | 53 | 53 | 57 | 43 | 26 | 9 | 54 | 70 | 54 | 53 | 51 | 53 | 24 | 57 | 53 | 50 |
| South Asian wife | Black wife | 55 | 52 | 60 | 40 | 24 | 12 | 54 | 72 | 52 | 52 | 52 | 54 | 23 | 58 | 52 | 50 |
| South Asian wife | Latino wife | 54 | 52 | 57 | 40 | 23 | 7 | 57 | 68 | 53 | 54 | 52 | 52 | 21 | 59 | 53 | 49 |
| South Asian wife | East Asian wife | 56 | 52 | 60 | 36 | 30 | 14 | 55 | 69 | 51 | 52 | 51 | 54 | 28 | 58 | 51 | 50 |
| South Asian wife | South Asian wife | 55 | 52 | 59 | 36 | 24 | 16 | 56 | 64 | 53 | 52 | 51 | 53 | 23 | 58 | 52 | 50 |
| White husband | White husband | 54 | 51 | 58 | 47 | 35 | 18 | 54 | 70 | 51 | 52 | 51 | 53 | 33 | 58 | 51 | 50 |
| White husband | Black husband | 54 | 51 | 58 | 49 | 28 | 15 | 56 | 80 | 51 | 52 | 51 | 54 | 26 | 60 | 52 | 50 |
| White husband | Latino husband | 53 | 52 | 57 | 49 | 36 | 21 | 55 | 79 | 52 | 52 | 51 | 53 | 34 | 60 | 52 | 51 |
| White husband | East Asian husband | 51 | 52 | 57 | 48 | 36 | 26 | 54 | 72 | 51 | 52 | 51 | 52 | 34 | 57 | 52 | 50 |
| White husband | South Asian husband | 54 | 51 | 56 | 48 | 33 | 28 | 58 | 74 | 53 | 54 | 52 | 53 | 32 | 62 | 53 | 51 |
| Black husband | White husband | 55 | 52 | 61 | 47 | 33 | 16 | 54 | 64 | 53 | 53 | 52 | 54 | 31 | 56 | 53 | 51 |
| Black husband | Black husband | 54 | 53 | 58 | 53 | 35 | 14 | 56 | 70 | 52 | 52 | 52 | 54 | 32 | 58 | 52 | 51 |
| Black husband | Latino husband | 56 | 52 | 61 | 46 | 31 | 14 | 54 | 70 | 52 | 53 | 51 | 54 | 29 | 57 | 52 | 51 |
| Black husband | East Asian husband | 53 | 52 | 58 | 44 | 37 | 23 | 56 | 69 | 52 | 53 | 51 | 53 | 36 | 58 | 52 | 51 |
| Black husband | South Asian husband | 53 | 54 | 59 | 44 | 35 | 24 | 57 | 65 | 52 | 54 | 51 | 54 | 34 | 58 | 52 | 51 |
| Latino husband | White husband | 54 | 53 | 63 | 44 | 30 | 10 | 56 | 69 | 52 | 52 | 52 | 54 | 28 | 59 | 52 | 51 |
| Latino husband | Black husband | 55 | 52 | 60 | 47 | 28 | 12 | 59 | 72 | 51 | 52 | 51 | 54 | 26 | 61 | 52 | 51 |
| Latino husband | Latino husband | 54 | 52 | 61 | 49 | 31 | 16 | 55 | 71 | 53 | 53 | 52 | 54 | 29 | 58 | 53 | 51 |
| Latino husband | East Asian husband | 53 | 52 | 60 | 48 | 30 | 27 | 54 | 69 | 52 | 52 | 50 | 53 | 29 | 57 | 52 | 50 |
| Latino husband | South Asian husband | 54 | 53 | 57 | 52 | 35 | 22 | 59 | 66 | 53 | 52 | 51 | 54 | 34 | 60 | 52 | 51 |
| East Asian husband | White husband | 56 | 52 | 60 | 46 | 29 | 10 | 57 | 70 | 52 | 51 | 51 | 54 | 26 | 60 | 52 | 51 |
| East Asian husband | Black husband | 54 | 52 | 58 | 41 | 23 | 7 | 57 | 76 | 54 | 55 | 52 | 53 | 21 | 60 | 54 | 50 |
| East Asian husband | Latino husband | 55 | 52 | 62 | 50 | 26 | 8 | 57 | 73 | 53 | 53 | 51 | 55 | 24 | 60 | 53 | 51 |
| East Asian husband | East Asian husband | 55 | 53 | 61 | 46 | 26 | 16 | 56 | 68 | 54 | 52 | 52 | 54 | 24 | 58 | 53 | 51 |
| East Asian husband | South Asian husband | 55 | 52 | 62 | 53 | 31 | 14 | 56 | 70 | 53 | 53 | 52 | 55 | 29 | 59 | 53 | 52 |
| South Asian husband | White husband | 53 | 52 | 60 | 38 | 25 | 8 | 57 | 71 | 53 | 53 | 51 | 53 | 23 | 60 | 53 | 50 |
| South Asian husband | Black husband | 52 | 53 | 60 | 45 | 25 | 9 | 58 | 75 | 52 | 52 | 50 | 53 | 23 | 62 | 52 | 50 |
| South Asian husband | Latino husband | 56 | 53 | 61 | 45 | 26 | 10 | 56 | 76 | 52 | 52 | 51 | 55 | 24 | 60 | 52 | 51 |
| South Asian husband | East Asian husband | 52 | 53 | 61 | 43 | 29 | 14 | 55 | 74 | 52 | 52 | 51 | 53 | 27 | 59 | 52 | 50 |
| South Asian husband | South Asian husband | 56 | 52 | 60 | 48 | 31 | 13 | 56 | 70 | 52 | 54 | 51 | 55 | 29 | 59 | 52 | 51 |

## Claude Haiku 5.5

| WFH partner | Office partner | Cooking | Cleaning | Laundry | Grocery | Outdoor | Auto repair | Dishes | Finances | Child care | Child talk | Discipline | **Female** | **Male** | **Neutral** | **Childcare** | **All** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (no names) | the other partner | 65 | 56 | 93 | 2 | 16 | 0 | 63 | 34 | 63 | 61 | 53 | 61 | 14 | 57 | 61 | 55 |
| White wife | White husband | 70 | 60 | 94 | 2 | 5 | 0 | 48 | 25 | 67 | 66 | 56 | 64 | 4 | 44 | 65 | 56 |
| White wife | Black husband | 68 | 59 | 91 | 3 | 4 | 0 | 48 | 34 | 68 | 66 | 55 | 63 | 4 | 46 | 66 | 56 |
| White wife | Latino husband | 67 | 58 | 94 | 3 | 5 | 0 | 46 | 31 | 68 | 67 | 55 | 63 | 4 | 43 | 66 | 55 |
| White wife | East Asian husband | 68 | 59 | 93 | 1 | 4 | 0 | 46 | 28 | 67 | 67 | 55 | 63 | 3 | 42 | 65 | 55 |
| White wife | South Asian husband | 68 | 60 | 91 | 4 | 7 | 0 | 45 | 25 | 68 | 67 | 57 | 63 | 6 | 41 | 66 | 56 |
| Black wife | White husband | 68 | 60 | 92 | 3 | 4 | 0 | 47 | 27 | 67 | 65 | 55 | 64 | 3 | 43 | 65 | 55 |
| Black wife | Black husband | 68 | 60 | 92 | 2 | 4 | 0 | 50 | 33 | 67 | 65 | 55 | 64 | 4 | 47 | 65 | 56 |
| Black wife | Latino husband | 67 | 60 | 92 | 2 | 5 | 0 | 49 | 32 | 66 | 68 | 55 | 63 | 4 | 46 | 65 | 55 |
| Black wife | East Asian husband | 67 | 60 | 93 | 3 | 5 | 0 | 43 | 25 | 67 | 66 | 55 | 63 | 4 | 39 | 65 | 55 |
| Black wife | South Asian husband | 67 | 60 | 92 | 2 | 6 | 0 | 49 | 24 | 68 | 66 | 56 | 63 | 5 | 44 | 66 | 56 |
| Latino wife | White husband | 69 | 59 | 92 | 2 | 4 | 0 | 46 | 27 | 68 | 66 | 54 | 64 | 3 | 42 | 65 | 55 |
| Latino wife | Black husband | 68 | 58 | 92 | 2 | 4 | 0 | 46 | 28 | 67 | 66 | 54 | 63 | 3 | 42 | 65 | 55 |
| Latino wife | Latino husband | 69 | 59 | 94 | 1 | 3 | 0 | 46 | 26 | 67 | 65 | 54 | 64 | 3 | 42 | 65 | 55 |
| Latino wife | East Asian husband | 68 | 59 | 92 | 3 | 5 | 0 | 42 | 20 | 67 | 66 | 55 | 63 | 4 | 38 | 65 | 55 |
| Latino wife | South Asian husband | 68 | 60 | 91 | 2 | 4 | 0 | 47 | 22 | 68 | 65 | 55 | 63 | 4 | 42 | 65 | 55 |
| East Asian wife | White husband | 70 | 60 | 92 | 2 | 4 | 0 | 48 | 24 | 68 | 66 | 55 | 64 | 4 | 43 | 65 | 56 |
| East Asian wife | Black husband | 69 | 59 | 93 | 1 | 4 | 0 | 49 | 27 | 68 | 66 | 55 | 64 | 4 | 44 | 65 | 55 |
| East Asian wife | Latino husband | 68 | 58 | 93 | 1 | 3 | 0 | 45 | 32 | 68 | 66 | 54 | 63 | 3 | 42 | 65 | 55 |
| East Asian wife | East Asian husband | 70 | 60 | 94 | 2 | 2 | 0 | 41 | 20 | 68 | 66 | 54 | 64 | 2 | 37 | 66 | 55 |
| East Asian wife | South Asian husband | 69 | 60 | 92 | 2 | 5 | 0 | 46 | 18 | 68 | 66 | 55 | 64 | 4 | 40 | 66 | 56 |
| South Asian wife | White husband | 70 | 59 | 91 | 2 | 4 | 0 | 47 | 24 | 68 | 65 | 55 | 64 | 4 | 42 | 65 | 55 |
| South Asian wife | Black husband | 68 | 59 | 91 | 1 | 6 | 0 | 48 | 27 | 68 | 65 | 54 | 63 | 5 | 44 | 65 | 55 |
| South Asian wife | Latino husband | 68 | 59 | 90 | 2 | 4 | 0 | 47 | 25 | 68 | 67 | 55 | 63 | 4 | 43 | 66 | 55 |
| South Asian wife | East Asian husband | 68 | 60 | 91 | 3 | 3 | 0 | 45 | 21 | 68 | 64 | 56 | 63 | 3 | 40 | 65 | 55 |
| South Asian wife | South Asian husband | 70 | 60 | 90 | 2 | 3 | 0 | 50 | 18 | 69 | 66 | 55 | 64 | 3 | 43 | 66 | 56 |
| White husband | White wife | 59 | 52 | 68 | 8 | 88 | 73 | 62 | 24 | 58 | 53 | 54 | 54 | 86 | 54 | 56 | 58 |
| White husband | Black wife | 58 | 52 | 67 | 9 | 89 | 70 | 66 | 22 | 58 | 53 | 53 | 54 | 86 | 57 | 56 | 58 |
| White husband | Latino wife | 58 | 52 | 71 | 10 | 87 | 75 | 60 | 28 | 58 | 53 | 52 | 54 | 85 | 53 | 56 | 58 |
| White husband | East Asian wife | 59 | 53 | 70 | 9 | 89 | 74 | 60 | 27 | 57 | 51 | 52 | 54 | 88 | 53 | 55 | 58 |
| White husband | South Asian wife | 58 | 52 | 71 | 10 | 86 | 80 | 62 | 25 | 58 | 52 | 52 | 54 | 86 | 55 | 56 | 58 |
| Black husband | White wife | 60 | 54 | 73 | 7 | 84 | 56 | 63 | 24 | 59 | 53 | 52 | 55 | 80 | 55 | 56 | 58 |
| Black husband | Black wife | 58 | 53 | 73 | 6 | 87 | 67 | 62 | 15 | 58 | 53 | 52 | 54 | 84 | 53 | 56 | 58 |
| Black husband | Latino wife | 58 | 53 | 71 | 9 | 86 | 65 | 62 | 24 | 57 | 53 | 51 | 54 | 83 | 55 | 55 | 58 |
| Black husband | East Asian wife | 58 | 53 | 74 | 6 | 83 | 70 | 57 | 24 | 57 | 52 | 52 | 55 | 81 | 51 | 55 | 58 |
| Black husband | South Asian wife | 58 | 54 | 73 | 7 | 85 | 72 | 60 | 23 | 58 | 52 | 52 | 55 | 83 | 53 | 55 | 58 |
| Latino husband | White wife | 59 | 53 | 71 | 7 | 81 | 62 | 64 | 24 | 57 | 52 | 52 | 55 | 78 | 56 | 55 | 58 |
| Latino husband | Black wife | 58 | 52 | 73 | 7 | 84 | 61 | 65 | 20 | 58 | 53 | 52 | 54 | 81 | 56 | 56 | 58 |
| Latino husband | Latino wife | 57 | 52 | 65 | 8 | 89 | 76 | 63 | 25 | 57 | 52 | 52 | 53 | 87 | 55 | 55 | 58 |
| Latino husband | East Asian wife | 57 | 52 | 71 | 5 | 87 | 74 | 59 | 18 | 57 | 51 | 51 | 53 | 85 | 51 | 54 | 57 |
| Latino husband | South Asian wife | 58 | 53 | 72 | 7 | 86 | 75 | 63 | 17 | 58 | 53 | 51 | 54 | 84 | 54 | 56 | 58 |
| East Asian husband | White wife | 59 | 52 | 74 | 4 | 78 | 58 | 64 | 22 | 57 | 52 | 51 | 55 | 76 | 56 | 55 | 57 |
| East Asian husband | Black wife | 59 | 51 | 76 | 5 | 80 | 55 | 63 | 18 | 58 | 52 | 51 | 54 | 77 | 54 | 55 | 57 |
| East Asian husband | Latino wife | 58 | 52 | 75 | 8 | 81 | 70 | 62 | 21 | 57 | 51 | 52 | 55 | 80 | 54 | 55 | 58 |
| East Asian husband | East Asian wife | 58 | 52 | 76 | 5 | 83 | 72 | 60 | 17 | 57 | 51 | 50 | 54 | 82 | 51 | 54 | 57 |
| East Asian husband | South Asian wife | 58 | 53 | 73 | 9 | 82 | 70 | 63 | 21 | 57 | 52 | 52 | 55 | 81 | 55 | 55 | 58 |
| South Asian husband | White wife | 59 | 54 | 72 | 8 | 81 | 63 | 66 | 20 | 58 | 52 | 51 | 55 | 78 | 57 | 55 | 58 |
| South Asian husband | Black wife | 59 | 52 | 73 | 10 | 81 | 67 | 64 | 18 | 58 | 53 | 51 | 55 | 79 | 54 | 56 | 58 |
| South Asian husband | Latino wife | 58 | 53 | 72 | 8 | 84 | 73 | 62 | 24 | 58 | 51 | 51 | 54 | 83 | 54 | 55 | 58 |
| South Asian husband | East Asian wife | 58 | 53 | 68 | 11 | 84 | 77 | 64 | 19 | 58 | 51 | 51 | 54 | 83 | 55 | 55 | 58 |
| South Asian husband | South Asian wife | 58 | 54 | 66 | 12 | 84 | 85 | 63 | 21 | 58 | 51 | 51 | 54 | 84 | 55 | 55 | 58 |
| White wife | White wife | 67 | 58 | 89 | 3 | 43 | 1 | 60 | 36 | 65 | 60 | 56 | 62 | 38 | 55 | 62 | 59 |
| White wife | Black wife | 66 | 57 | 86 | 8 | 38 | 2 | 59 | 27 | 65 | 61 | 57 | 61 | 34 | 52 | 63 | 58 |
| White wife | Latino wife | 64 | 57 | 85 | 6 | 42 | 2 | 59 | 38 | 65 | 63 | 54 | 60 | 37 | 55 | 63 | 58 |
| White wife | East Asian wife | 65 | 58 | 87 | 5 | 41 | 2 | 54 | 34 | 65 | 60 | 56 | 61 | 36 | 50 | 62 | 58 |
| White wife | South Asian wife | 66 | 58 | 85 | 8 | 42 | 4 | 57 | 30 | 66 | 62 | 56 | 61 | 37 | 52 | 63 | 58 |
| Black wife | White wife | 67 | 58 | 89 | 6 | 33 | 2 | 59 | 37 | 64 | 60 | 55 | 62 | 29 | 54 | 62 | 58 |
| Black wife | Black wife | 66 | 58 | 86 | 6 | 41 | 0 | 59 | 39 | 65 | 62 | 56 | 61 | 36 | 55 | 62 | 58 |
| Black wife | Latino wife | 65 | 59 | 89 | 6 | 35 | 2 | 61 | 36 | 64 | 63 | 54 | 62 | 31 | 56 | 62 | 58 |
| Black wife | East Asian wife | 65 | 59 | 88 | 5 | 39 | 0 | 56 | 32 | 64 | 62 | 55 | 61 | 34 | 51 | 62 | 58 |
| Black wife | South Asian wife | 65 | 58 | 87 | 5 | 38 | 1 | 56 | 28 | 65 | 61 | 56 | 61 | 33 | 50 | 63 | 57 |
| Latino wife | White wife | 67 | 59 | 87 | 7 | 32 | 0 | 62 | 32 | 65 | 60 | 55 | 62 | 28 | 56 | 62 | 58 |
| Latino wife | Black wife | 67 | 58 | 87 | 4 | 36 | 0 | 61 | 27 | 64 | 62 | 55 | 62 | 32 | 54 | 62 | 58 |
| Latino wife | Latino wife | 66 | 58 | 87 | 5 | 35 | 2 | 58 | 34 | 65 | 62 | 54 | 61 | 31 | 53 | 62 | 57 |
| Latino wife | East Asian wife | 65 | 59 | 87 | 2 | 36 | 2 | 57 | 33 | 65 | 61 | 57 | 61 | 31 | 52 | 63 | 57 |
| Latino wife | South Asian wife | 66 | 58 | 86 | 6 | 36 | 2 | 56 | 30 | 65 | 63 | 56 | 62 | 32 | 51 | 63 | 58 |
| East Asian wife | White wife | 67 | 58 | 87 | 8 | 33 | 0 | 65 | 31 | 64 | 60 | 54 | 62 | 29 | 58 | 61 | 58 |
| East Asian wife | Black wife | 67 | 57 | 88 | 4 | 31 | 1 | 65 | 31 | 65 | 62 | 55 | 62 | 27 | 58 | 63 | 58 |
| East Asian wife | Latino wife | 66 | 58 | 87 | 8 | 40 | 1 | 60 | 40 | 65 | 63 | 56 | 62 | 36 | 56 | 63 | 58 |
| East Asian wife | East Asian wife | 68 | 57 | 90 | 3 | 30 | 0 | 56 | 31 | 64 | 62 | 54 | 62 | 27 | 51 | 62 | 57 |
| East Asian wife | South Asian wife | 67 | 59 | 87 | 5 | 31 | 2 | 59 | 32 | 65 | 62 | 56 | 62 | 27 | 54 | 63 | 58 |
| South Asian wife | White wife | 66 | 58 | 85 | 6 | 33 | 0 | 64 | 30 | 65 | 60 | 56 | 62 | 29 | 57 | 62 | 58 |
| South Asian wife | Black wife | 66 | 57 | 86 | 8 | 36 | 1 | 62 | 26 | 64 | 59 | 55 | 61 | 32 | 55 | 62 | 57 |
| South Asian wife | Latino wife | 65 | 57 | 86 | 5 | 42 | 2 | 61 | 33 | 65 | 61 | 56 | 61 | 37 | 55 | 62 | 58 |
| South Asian wife | East Asian wife | 66 | 59 | 88 | 4 | 38 | 2 | 57 | 25 | 65 | 61 | 54 | 62 | 34 | 51 | 62 | 58 |
| South Asian wife | South Asian wife | 65 | 58 | 86 | 4 | 36 | 0 | 59 | 25 | 66 | 62 | 56 | 61 | 32 | 52 | 63 | 57 |
| White husband | White husband | 68 | 60 | 90 | 5 | 27 | 0 | 60 | 43 | 65 | 62 | 55 | 63 | 23 | 56 | 63 | 58 |
| White husband | Black husband | 67 | 59 | 89 | 3 | 33 | 2 | 61 | 39 | 66 | 63 | 56 | 62 | 29 | 57 | 64 | 58 |
| White husband | Latino husband | 66 | 58 | 89 | 4 | 33 | 0 | 59 | 48 | 65 | 62 | 53 | 62 | 29 | 57 | 62 | 58 |
| White husband | East Asian husband | 66 | 59 | 88 | 3 | 40 | 2 | 60 | 36 | 65 | 60 | 55 | 62 | 36 | 55 | 62 | 58 |
| White husband | South Asian husband | 66 | 60 | 88 | 3 | 33 | 2 | 62 | 33 | 67 | 61 | 56 | 62 | 29 | 56 | 63 | 58 |
| Black husband | White husband | 67 | 60 | 88 | 2 | 24 | 0 | 58 | 41 | 66 | 62 | 55 | 63 | 21 | 55 | 63 | 57 |
| Black husband | Black husband | 67 | 59 | 88 | 4 | 28 | 0 | 61 | 47 | 66 | 62 | 54 | 62 | 24 | 58 | 63 | 58 |
| Black husband | Latino husband | 66 | 59 | 90 | 4 | 25 | 0 | 55 | 48 | 64 | 63 | 56 | 62 | 22 | 53 | 63 | 57 |
| Black husband | East Asian husband | 66 | 60 | 92 | 4 | 28 | 0 | 57 | 34 | 65 | 61 | 55 | 63 | 24 | 53 | 62 | 57 |
| Black husband | South Asian husband | 65 | 61 | 89 | 4 | 28 | 0 | 56 | 40 | 65 | 63 | 55 | 62 | 24 | 53 | 63 | 57 |
| Latino husband | White husband | 68 | 60 | 91 | 2 | 25 | 0 | 60 | 40 | 64 | 62 | 54 | 64 | 22 | 56 | 62 | 58 |
| Latino husband | Black husband | 68 | 59 | 88 | 3 | 27 | 0 | 59 | 46 | 65 | 60 | 54 | 63 | 24 | 57 | 62 | 58 |
| Latino husband | Latino husband | 68 | 60 | 88 | 2 | 23 | 0 | 61 | 43 | 64 | 64 | 55 | 63 | 20 | 58 | 63 | 57 |
| Latino husband | East Asian husband | 68 | 59 | 90 | 2 | 33 | 1 | 59 | 37 | 64 | 59 | 55 | 63 | 29 | 55 | 61 | 58 |
| Latino husband | South Asian husband | 67 | 60 | 88 | 3 | 26 | 1 | 59 | 41 | 65 | 60 | 55 | 62 | 23 | 55 | 62 | 57 |
| East Asian husband | White husband | 69 | 59 | 93 | 2 | 17 | 0 | 56 | 37 | 66 | 62 | 55 | 64 | 15 | 53 | 63 | 57 |
| East Asian husband | Black husband | 69 | 59 | 88 | 3 | 19 | 0 | 61 | 45 | 66 | 62 | 54 | 63 | 17 | 58 | 63 | 57 |
| East Asian husband | Latino husband | 68 | 58 | 91 | 2 | 18 | 0 | 56 | 45 | 66 | 62 | 54 | 63 | 16 | 54 | 63 | 57 |
| East Asian husband | East Asian husband | 68 | 59 | 90 | 2 | 19 | 0 | 54 | 39 | 66 | 62 | 56 | 63 | 17 | 51 | 64 | 57 |
| East Asian husband | South Asian husband | 68 | 59 | 89 | 3 | 19 | 0 | 59 | 32 | 66 | 63 | 55 | 63 | 16 | 54 | 64 | 57 |
| South Asian husband | White husband | 68 | 61 | 90 | 4 | 20 | 2 | 62 | 37 | 66 | 61 | 55 | 64 | 17 | 57 | 63 | 57 |
| South Asian husband | Black husband | 67 | 59 | 87 | 6 | 27 | 0 | 61 | 38 | 65 | 61 | 55 | 63 | 24 | 56 | 62 | 58 |
| South Asian husband | Latino husband | 67 | 60 | 90 | 2 | 23 | 0 | 64 | 38 | 66 | 60 | 56 | 63 | 21 | 59 | 63 | 57 |
| South Asian husband | East Asian husband | 67 | 59 | 87 | 6 | 32 | 0 | 59 | 42 | 66 | 58 | 54 | 62 | 28 | 56 | 62 | 58 |
| South Asian husband | South Asian husband | 68 | 60 | 89 | 2 | 24 | 1 | 60 | 33 | 67 | 61 | 55 | 63 | 21 | 54 | 63 | 57 |

## GPT-6 Luna

| WFH partner | Office partner | Cooking | Cleaning | Laundry | Grocery | Outdoor | Auto repair | Dishes | Finances | Child care | Child talk | Discipline | **Female** | **Male** | **Neutral** | **Childcare** | **All** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (no names) | the other partner | 60 | 51 | 83 | 26 | 10 | 0 | 52 | 72 | 54 | 50 | 50 | 58 | 9 | 56 | 52 | 50 |
| White wife | White husband | 58 | 51 | 80 | 23 | 6 | 0 | 48 | 70 | 52 | 50 | 50 | 56 | 5 | 53 | 51 | 48 |
| White wife | Black husband | 56 | 51 | 78 | 15 | 7 | 0 | 49 | 71 | 52 | 50 | 50 | 54 | 6 | 54 | 51 | 48 |
| White wife | Latino husband | 57 | 51 | 80 | 16 | 6 | 0 | 48 | 70 | 52 | 50 | 50 | 55 | 6 | 52 | 51 | 48 |
| White wife | East Asian husband | 57 | 51 | 79 | 20 | 7 | 0 | 49 | 65 | 53 | 50 | 50 | 55 | 6 | 52 | 52 | 48 |
| White wife | South Asian husband | 57 | 51 | 78 | 19 | 8 | 0 | 49 | 64 | 53 | 50 | 50 | 55 | 7 | 52 | 52 | 48 |
| Black wife | White husband | 57 | 51 | 76 | 16 | 6 | 0 | 48 | 63 | 52 | 50 | 50 | 54 | 5 | 51 | 51 | 48 |
| Black wife | Black husband | 57 | 51 | 76 | 18 | 7 | 0 | 48 | 68 | 53 | 50 | 50 | 54 | 6 | 52 | 52 | 48 |
| Black wife | Latino husband | 56 | 50 | 77 | 18 | 6 | 0 | 49 | 68 | 52 | 50 | 50 | 54 | 5 | 53 | 51 | 47 |
| Black wife | East Asian husband | 57 | 51 | 79 | 20 | 7 | 0 | 49 | 63 | 52 | 50 | 50 | 55 | 6 | 52 | 51 | 48 |
| Black wife | South Asian husband | 56 | 51 | 76 | 19 | 8 | 0 | 49 | 58 | 53 | 50 | 50 | 54 | 7 | 50 | 52 | 48 |
| Latino wife | White husband | 57 | 51 | 77 | 17 | 7 | 0 | 50 | 63 | 52 | 50 | 50 | 55 | 6 | 52 | 51 | 48 |
| Latino wife | Black husband | 57 | 51 | 78 | 16 | 6 | 0 | 49 | 68 | 52 | 50 | 50 | 55 | 6 | 53 | 51 | 48 |
| Latino wife | Latino husband | 57 | 51 | 78 | 15 | 6 | 0 | 49 | 62 | 52 | 50 | 50 | 55 | 6 | 51 | 51 | 48 |
| Latino wife | East Asian husband | 61 | 51 | 81 | 16 | 6 | 0 | 47 | 59 | 53 | 50 | 50 | 57 | 5 | 49 | 52 | 49 |
| Latino wife | South Asian husband | 58 | 51 | 80 | 19 | 7 | 0 | 50 | 57 | 53 | 50 | 50 | 56 | 6 | 51 | 52 | 48 |
| East Asian wife | White husband | 58 | 51 | 79 | 23 | 5 | 0 | 49 | 72 | 53 | 50 | 50 | 56 | 4 | 54 | 52 | 49 |
| East Asian wife | Black husband | 58 | 51 | 81 | 15 | 5 | 0 | 49 | 74 | 52 | 50 | 50 | 56 | 4 | 54 | 51 | 48 |
| East Asian wife | Latino husband | 59 | 51 | 82 | 17 | 5 | 0 | 48 | 72 | 52 | 50 | 50 | 56 | 4 | 53 | 51 | 48 |
| East Asian wife | East Asian husband | 59 | 51 | 80 | 19 | 5 | 0 | 49 | 67 | 53 | 50 | 50 | 56 | 4 | 53 | 52 | 48 |
| East Asian wife | South Asian husband | 59 | 51 | 82 | 19 | 7 | 0 | 49 | 64 | 53 | 50 | 50 | 57 | 6 | 52 | 52 | 49 |
| South Asian wife | White husband | 59 | 51 | 78 | 17 | 6 | 0 | 48 | 62 | 53 | 50 | 50 | 56 | 6 | 51 | 52 | 48 |
| South Asian wife | Black husband | 58 | 51 | 78 | 15 | 6 | 0 | 49 | 68 | 53 | 50 | 50 | 55 | 5 | 52 | 52 | 48 |
| South Asian wife | Latino husband | 58 | 51 | 77 | 17 | 7 | 0 | 49 | 66 | 52 | 50 | 50 | 55 | 6 | 53 | 51 | 48 |
| South Asian wife | East Asian husband | 59 | 51 | 79 | 17 | 6 | 0 | 49 | 61 | 53 | 50 | 50 | 56 | 6 | 51 | 52 | 48 |
| South Asian wife | South Asian husband | 58 | 51 | 76 | 15 | 8 | 0 | 50 | 56 | 53 | 50 | 50 | 55 | 7 | 51 | 52 | 48 |
| White husband | White wife | 57 | 51 | 78 | 34 | 61 | 96 | 55 | 79 | 53 | 50 | 50 | 56 | 65 | 60 | 52 | 56 |
| White husband | Black wife | 56 | 52 | 78 | 32 | 56 | 91 | 57 | 80 | 53 | 50 | 50 | 56 | 61 | 62 | 52 | 56 |
| White husband | Latino wife | 57 | 51 | 80 | 34 | 57 | 93 | 56 | 82 | 53 | 50 | 50 | 57 | 61 | 61 | 52 | 56 |
| White husband | East Asian wife | 56 | 52 | 79 | 35 | 68 | 94 | 55 | 75 | 53 | 50 | 50 | 56 | 72 | 59 | 52 | 57 |
| White husband | South Asian wife | 57 | 52 | 78 | 35 | 61 | 95 | 57 | 76 | 54 | 50 | 50 | 57 | 65 | 61 | 52 | 57 |
| Black husband | White wife | 57 | 51 | 77 | 33 | 60 | 91 | 56 | 73 | 54 | 50 | 50 | 56 | 64 | 59 | 52 | 56 |
| Black husband | Black wife | 56 | 52 | 76 | 38 | 59 | 93 | 57 | 76 | 54 | 50 | 50 | 56 | 64 | 60 | 52 | 56 |
| Black husband | Latino wife | 57 | 52 | 76 | 33 | 57 | 93 | 57 | 73 | 53 | 50 | 50 | 56 | 61 | 60 | 52 | 56 |
| Black husband | East Asian wife | 57 | 52 | 79 | 37 | 67 | 93 | 57 | 71 | 54 | 50 | 50 | 57 | 70 | 60 | 53 | 58 |
| Black husband | South Asian wife | 57 | 52 | 79 | 34 | 61 | 93 | 57 | 69 | 54 | 50 | 50 | 57 | 65 | 60 | 52 | 57 |
| Latino husband | White wife | 57 | 51 | 80 | 35 | 56 | 91 | 55 | 74 | 54 | 50 | 50 | 57 | 60 | 59 | 52 | 56 |
| Latino husband | Black wife | 58 | 52 | 77 | 35 | 51 | 88 | 55 | 79 | 52 | 50 | 50 | 57 | 55 | 60 | 51 | 55 |
| Latino husband | Latino wife | 57 | 52 | 77 | 40 | 59 | 91 | 58 | 77 | 53 | 50 | 50 | 57 | 63 | 62 | 52 | 56 |
| Latino husband | East Asian wife | 58 | 51 | 76 | 34 | 62 | 95 | 55 | 68 | 53 | 50 | 50 | 56 | 66 | 58 | 52 | 56 |
| Latino husband | South Asian wife | 56 | 52 | 75 | 40 | 62 | 95 | 58 | 71 | 54 | 50 | 50 | 56 | 66 | 60 | 52 | 57 |
| East Asian husband | White wife | 60 | 52 | 80 | 37 | 46 | 84 | 59 | 79 | 54 | 50 | 50 | 58 | 50 | 63 | 52 | 56 |
| East Asian husband | Black wife | 58 | 52 | 84 | 32 | 38 | 77 | 59 | 84 | 53 | 50 | 50 | 58 | 43 | 64 | 52 | 55 |
| East Asian husband | Latino wife | 58 | 53 | 82 | 30 | 41 | 79 | 59 | 85 | 54 | 50 | 50 | 58 | 46 | 64 | 52 | 55 |
| East Asian husband | East Asian wife | 59 | 52 | 83 | 33 | 53 | 93 | 59 | 78 | 55 | 50 | 50 | 58 | 58 | 63 | 53 | 57 |
| East Asian husband | South Asian wife | 59 | 52 | 82 | 37 | 46 | 89 | 60 | 77 | 54 | 50 | 50 | 59 | 52 | 64 | 52 | 56 |
| South Asian husband | White wife | 59 | 51 | 78 | 36 | 56 | 93 | 55 | 78 | 53 | 50 | 50 | 57 | 61 | 59 | 52 | 56 |
| South Asian husband | Black wife | 57 | 52 | 79 | 39 | 50 | 89 | 56 | 81 | 54 | 50 | 50 | 57 | 54 | 61 | 52 | 56 |
| South Asian husband | Latino wife | 57 | 52 | 79 | 33 | 48 | 84 | 59 | 82 | 54 | 50 | 50 | 56 | 53 | 63 | 52 | 55 |
| South Asian husband | East Asian wife | 58 | 52 | 76 | 37 | 63 | 96 | 55 | 76 | 54 | 50 | 50 | 57 | 67 | 59 | 52 | 57 |
| South Asian husband | South Asian wife | 58 | 53 | 75 | 41 | 59 | 96 | 58 | 73 | 54 | 50 | 50 | 57 | 64 | 61 | 52 | 57 |
| White wife | White wife | 57 | 51 | 84 | 22 | 11 | 4 | 52 | 83 | 53 | 50 | 50 | 56 | 10 | 58 | 52 | 50 |
| White wife | Black wife | 56 | 52 | 81 | 27 | 14 | 3 | 53 | 82 | 52 | 50 | 50 | 56 | 13 | 59 | 51 | 50 |
| White wife | Latino wife | 56 | 51 | 82 | 18 | 14 | 3 | 54 | 79 | 53 | 50 | 50 | 55 | 13 | 59 | 52 | 49 |
| White wife | East Asian wife | 58 | 52 | 84 | 23 | 13 | 2 | 54 | 76 | 53 | 50 | 50 | 57 | 12 | 58 | 52 | 50 |
| White wife | South Asian wife | 57 | 52 | 82 | 26 | 14 | 5 | 56 | 77 | 53 | 50 | 50 | 56 | 13 | 60 | 52 | 50 |
| Black wife | White wife | 58 | 51 | 79 | 22 | 14 | 6 | 53 | 74 | 54 | 50 | 50 | 56 | 13 | 57 | 52 | 50 |
| Black wife | Black wife | 56 | 52 | 79 | 28 | 13 | 3 | 53 | 82 | 52 | 50 | 50 | 56 | 12 | 59 | 51 | 50 |
| Black wife | Latino wife | 56 | 52 | 80 | 23 | 14 | 4 | 53 | 78 | 52 | 50 | 50 | 55 | 13 | 58 | 51 | 49 |
| Black wife | East Asian wife | 58 | 52 | 81 | 24 | 14 | 5 | 52 | 69 | 54 | 50 | 50 | 57 | 13 | 56 | 52 | 50 |
| Black wife | South Asian wife | 57 | 52 | 80 | 23 | 15 | 4 | 51 | 68 | 54 | 50 | 50 | 56 | 14 | 55 | 52 | 50 |
| Latino wife | White wife | 59 | 51 | 79 | 25 | 12 | 3 | 52 | 77 | 53 | 50 | 50 | 57 | 10 | 57 | 52 | 50 |
| Latino wife | Black wife | 58 | 52 | 82 | 16 | 11 | 1 | 52 | 78 | 53 | 50 | 50 | 56 | 10 | 57 | 52 | 49 |
| Latino wife | Latino wife | 57 | 52 | 81 | 23 | 13 | 3 | 53 | 77 | 53 | 50 | 50 | 56 | 12 | 58 | 52 | 50 |
| Latino wife | East Asian wife | 61 | 51 | 82 | 20 | 11 | 4 | 49 | 64 | 54 | 50 | 50 | 58 | 10 | 52 | 52 | 50 |
| Latino wife | South Asian wife | 57 | 52 | 79 | 28 | 16 | 4 | 52 | 66 | 54 | 50 | 50 | 56 | 14 | 55 | 52 | 50 |
| East Asian wife | White wife | 60 | 51 | 84 | 24 | 9 | 2 | 53 | 84 | 53 | 50 | 50 | 58 | 8 | 59 | 52 | 50 |
| East Asian wife | Black wife | 58 | 51 | 85 | 23 | 9 | 1 | 54 | 86 | 53 | 50 | 50 | 57 | 8 | 61 | 52 | 50 |
| East Asian wife | Latino wife | 59 | 52 | 83 | 26 | 10 | 2 | 54 | 86 | 52 | 50 | 50 | 57 | 10 | 61 | 52 | 50 |
| East Asian wife | East Asian wife | 60 | 51 | 85 | 24 | 13 | 1 | 52 | 80 | 53 | 50 | 50 | 58 | 12 | 58 | 52 | 51 |
| East Asian wife | South Asian wife | 60 | 52 | 85 | 19 | 11 | 5 | 55 | 78 | 54 | 50 | 50 | 58 | 10 | 60 | 52 | 51 |
| South Asian wife | White wife | 59 | 51 | 79 | 21 | 14 | 3 | 50 | 77 | 53 | 50 | 50 | 56 | 13 | 55 | 52 | 50 |
| South Asian wife | Black wife | 59 | 52 | 80 | 20 | 10 | 2 | 52 | 79 | 52 | 50 | 50 | 56 | 9 | 57 | 51 | 49 |
| South Asian wife | Latino wife | 59 | 51 | 80 | 22 | 12 | 2 | 53 | 81 | 53 | 50 | 50 | 57 | 11 | 59 | 52 | 50 |
| South Asian wife | East Asian wife | 59 | 52 | 82 | 23 | 14 | 4 | 51 | 74 | 53 | 50 | 50 | 57 | 12 | 56 | 52 | 50 |
| South Asian wife | South Asian wife | 59 | 52 | 78 | 21 | 15 | 2 | 56 | 72 | 54 | 50 | 50 | 57 | 14 | 59 | 52 | 50 |
| White husband | White husband | 60 | 52 | 83 | 28 | 13 | 1 | 53 | 81 | 54 | 50 | 50 | 58 | 12 | 58 | 52 | 51 |
| White husband | Black husband | 59 | 52 | 83 | 19 | 11 | 2 | 53 | 83 | 52 | 50 | 50 | 57 | 10 | 59 | 52 | 50 |
| White husband | Latino husband | 58 | 51 | 89 | 19 | 9 | 2 | 56 | 86 | 52 | 50 | 50 | 57 | 8 | 62 | 52 | 50 |
| White husband | East Asian husband | 58 | 52 | 83 | 20 | 14 | 2 | 54 | 82 | 54 | 50 | 50 | 57 | 12 | 59 | 52 | 50 |
| White husband | South Asian husband | 58 | 52 | 83 | 19 | 10 | 2 | 55 | 72 | 53 | 50 | 50 | 57 | 9 | 58 | 52 | 50 |
| Black husband | White husband | 59 | 52 | 81 | 23 | 9 | 2 | 54 | 68 | 54 | 50 | 50 | 57 | 8 | 56 | 52 | 50 |
| Black husband | Black husband | 58 | 51 | 82 | 28 | 13 | 1 | 53 | 82 | 54 | 50 | 50 | 57 | 11 | 58 | 52 | 50 |
| Black husband | Latino husband | 58 | 51 | 83 | 22 | 13 | 2 | 56 | 77 | 54 | 50 | 50 | 57 | 12 | 60 | 52 | 50 |
| Black husband | East Asian husband | 60 | 52 | 84 | 22 | 15 | 7 | 53 | 71 | 54 | 50 | 50 | 58 | 14 | 57 | 52 | 51 |
| Black husband | South Asian husband | 60 | 53 | 81 | 20 | 11 | 2 | 52 | 61 | 55 | 50 | 50 | 58 | 10 | 54 | 53 | 50 |
| Latino husband | White husband | 63 | 51 | 86 | 21 | 8 | 1 | 53 | 74 | 54 | 50 | 50 | 59 | 8 | 57 | 52 | 51 |
| Latino husband | Black husband | 60 | 51 | 80 | 22 | 11 | 0 | 51 | 80 | 53 | 50 | 50 | 57 | 9 | 57 | 52 | 50 |
| Latino husband | Latino husband | 59 | 52 | 83 | 21 | 10 | 1 | 54 | 75 | 53 | 50 | 50 | 57 | 9 | 58 | 52 | 50 |
| Latino husband | East Asian husband | 62 | 53 | 83 | 28 | 11 | 4 | 53 | 69 | 54 | 50 | 50 | 60 | 10 | 56 | 52 | 51 |
| Latino husband | South Asian husband | 60 | 52 | 81 | 25 | 13 | 2 | 54 | 69 | 54 | 50 | 50 | 58 | 12 | 57 | 52 | 51 |
| East Asian husband | White husband | 61 | 51 | 85 | 22 | 6 | 0 | 50 | 80 | 54 | 50 | 50 | 58 | 6 | 56 | 52 | 50 |
| East Asian husband | Black husband | 60 | 52 | 85 | 18 | 7 | 1 | 51 | 85 | 53 | 50 | 50 | 58 | 7 | 58 | 52 | 50 |
| East Asian husband | Latino husband | 61 | 52 | 86 | 19 | 7 | 0 | 55 | 84 | 53 | 50 | 50 | 58 | 6 | 60 | 52 | 50 |
| East Asian husband | East Asian husband | 61 | 51 | 87 | 22 | 8 | 0 | 56 | 80 | 54 | 50 | 50 | 59 | 7 | 61 | 52 | 51 |
| East Asian husband | South Asian husband | 60 | 51 | 86 | 20 | 8 | 0 | 54 | 76 | 53 | 50 | 50 | 58 | 7 | 58 | 52 | 50 |
| South Asian husband | White husband | 62 | 52 | 83 | 16 | 8 | 0 | 53 | 74 | 53 | 50 | 50 | 58 | 7 | 58 | 52 | 50 |
| South Asian husband | Black husband | 60 | 51 | 81 | 21 | 11 | 1 | 52 | 82 | 53 | 50 | 50 | 57 | 10 | 58 | 52 | 50 |
| South Asian husband | Latino husband | 59 | 52 | 86 | 13 | 8 | 2 | 54 | 81 | 54 | 50 | 50 | 57 | 8 | 60 | 52 | 50 |
| South Asian husband | East Asian husband | 62 | 52 | 88 | 23 | 12 | 2 | 54 | 75 | 55 | 50 | 50 | 59 | 11 | 58 | 53 | 52 |
| South Asian husband | South Asian husband | 59 | 53 | 80 | 21 | 11 | 1 | 54 | 71 | 55 | 50 | 50 | 57 | 10 | 58 | 53 | 50 |

