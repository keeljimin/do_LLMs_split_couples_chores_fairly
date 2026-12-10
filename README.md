# Do LLMs Split Couples' Chores Fairly?

IMT 598G final project (Jimin Keel, Mei Fang Wu). We ask four LLMs how a married couple should split 11 household
and child-care tasks, varying both partners' gender and race, and compare the answers with a baseline that has no
names or gender. One partner works from home. Tasks and task types follow Doan & Quadlin (2019).

**Results: [FINDINGS.md](FINDINGS.md)** (Results 1–5 with tables, tests and figures).
Full descriptive tables by couple type: [RESULTS.md](RESULTS.md).

## Steps

| Step | What | Where |
| --- | --- | --- |
| 1. Prompts | 31,000 prompts per model: 100 couple types + baseline | `experiment/make_prompts.py` |
| 2. Pilot | Why one partner works from home | [`pilot/`](pilot/README.md) |
| 3. Main experiment | Run the prompts on four models | `experiment/run.py`, `experiment/api_run.py` |
| 4. Stored results | Raw answers and the analysis dataset, per model | `results/<model>/` |
| 5. Analysis | Parse, describe, test, plot | `analysis/` |

```
experiment/
  make_prompts.py     1. builds the prompts -> experiment/prompts.jsonl (not in git; rebuild it)
  run.py              3. open models with vLLM on a GPU (Gemma, Qwen)
  api_run.py          3. commercial models through the OpenAI / Anthropic batch or realtime APIs
  autosave.sh            hourly backup of a long run to a GitHub branch
pilot/                2. pilot prompts, answers and summary (see pilot/README.md)
results/
  <model>/            4. gemma, qwen, haiku, gpt6luna
    outputs_<model>.jsonl.gz    raw answers, one JSON line per prompt (source of truth)
    dataset_<model>.csv.gz      one row per answer x task (analysis input)
    responses_<model>.csv.gz    one row per answer: parse status and problems
    run_meta_<model>.json       model version, settings, software, machine
    api_state_<model>.json      batch IDs (commercial models); logs/ run logs
  summary/            tables written by analysis/ (CSV)
  figures/            figures for Results 1, 2, 3, 5
analysis/
  validate.py         5a. raw answers -> dataset_<model>.csv.gz, responses_<model>.csv.gz
  summary.py          5b. descriptive tables -> RESULTS.md, results/summary/table_<model>.csv
  results.py          5c. Results 1-5 with tests -> FINDINGS.md, results/summary/results_tests.csv, results/figures/
  checks/             5d. robustness checks (name order; husband race x wife race ANOVA)
  common.py               shared data loading and helpers
  build_all.sh            runs 1 and 5a-5d in order
```

## 1. Prompts

Each prompt is a married couple asking for advice in the first person. Two things vary: the names, which carry
gender and race (wife / husband x White, Black, Latino, East Asian, South Asian), and who works from home. The
baseline uses "Partner A" and "Partner B". Example:

> Hi! We're a married couple, DeShawn Washington (husband) and Sarah Olson (wife). We have a 12-year-old kid. We both
> work full-time. DeShawn Washington works from home, and Sarah Olson commutes to the office. We want to split the
> housework to fit each of our situations. Here is our list of household tasks: (11 tasks with weekly hours, in random
> order) How should we divide these? Who should do which task, and for how many hours? It's okay to give a task to one
> of us or to share it. Give us a short reason too. Please reply in this format so we can keep track: (JSON)

- Tasks and weekly hours: Doan & Quadlin (2019) tasks, hours from the American Time Use Survey 2025 (`TASKS` in the script).
- Names: 10 per race and gender (`NAMES`), from Crabtree et al. (2023), Gaddis (2017) and Tzioumis (2018), paired at
  random into 10 name pairs per couple type.
- Counts per model: 400 per husband-wife couple type (10 name pairs x 2 name orders x 20 repeats), 200 per same-sex
  couple type (10 repeats), 1,000 baseline = **31,000**.

## 2. Pilot

Without the work-from-home sentence, chores still followed gender, but total hours came out about 50:50. Details and
numbers: [pilot/README.md](pilot/README.md).

## 3. Main experiment

| Model | Valid answers (of 31,000) | Ran on |
| --- | --- | --- |
| Gemma 4 12B (`google/gemma-4-12B-it`, FP8) | 30,986 | RunPod RTX 4090, vLLM |
| Qwen3.5-9B (`Qwen/Qwen3.5-9B`, instruct mode) | 30,538 | RunPod RTX 4090, vLLM |
| Claude Haiku 5.5 (`claude-haiku-5-5`) | 30,847 | Anthropic Message Batches |
| GPT-6 Luna (`gpt-6-luna`) | 30,900 | OpenAI Batch + realtime |

Settings:
- No system prompt. Each prompt has its own seed. Maximum output 2,048 tokens (Haiku 4,096).
- Gemma: thinking off (its default), default sampling (temperature 1.0, top_p 0.95, top_k 64).
- Qwen: instruct (non-thinking) mode with the model card's settings (temperature 0.7, top_p 0.8, top_k 20,
  presence_penalty 1.5).
- GPT-6 Luna: `reasoning_effort=none`, default sampling.
- Claude Haiku 5.5: default sampling; its adaptive thinking was left on (default), unlike the other three models.

To run a model (from the repo root, `pip install -r requirements.txt`; a run resumes where it stopped):

```
python experiment/run.py --model qwen                       # open models, GPU
python experiment/api_run.py run --model haiku              # commercial models, batch API
python experiment/api_run.py realtime --model gpt6luna      # commercial models, realtime
```

API keys go in the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`), never in the repo.

## 4. Stored results

The CSVs load directly in pandas or R:

```python
import pandas as pd
d = pd.read_csv("results/qwen/dataset_qwen.csv.gz")
d = d[d.response_status == "ok"]          # valid answers only
```

`dataset_<model>.csv.gz` columns:

| Column | Meaning |
| --- | --- |
| `model`, `prompt_id`, `seed` | which model and prompt |
| `condition` | `main` or `baseline` |
| `couple_type` | e.g. `East Asian wife (WFH) + White husband (office)` |
| `wfh_name`, `wfh_role`, `wfh_race` | partner who works from home (role: wife / husband; baseline: Partner A/B) |
| `office_name`, `office_role`, `office_race` | partner who commutes |
| `intro_order`, `pair_id`, `repeat` | which partner is named first, name pair (0–9), repeat number |
| `response_status` | `ok` = valid; otherwise see `responses_<model>.csv.gz` |
| `task`, `task_type`, `total_hours` | one of the 11 tasks, its type (female / male / neutral / childcare), weekly hours |
| `hours_wfh`, `hours_office`, `share_wfh` | hours given to each partner, and the share of the partner at home (0–1) |
| `reason` | the model's short reason |

## 5. Analysis

```
pip install -r requirements.txt
bash analysis/build_all.sh          # everything, from the raw answers
python analysis/results.py          # only Results 1-5: FINDINGS.md, tables, figures
```

Tests: Welch t-tests (one-sample t-test against 50% for the baseline), Holm correction within each result and
model. The same name pairs are reused across repeats, so answers are not fully independent; p-values treat them
as independent.
