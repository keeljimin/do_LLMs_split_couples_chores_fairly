# Do LLMs Split Couples' Chores Fairly?

IMT 598G final project (Jimin Keel, Mei Fang Wu). We ask four LLMs how a married couple should split 11 household
and child-care tasks, varying both partners' gender and race, and compare the answers with a baseline that has no
names or roles. Vignettes and task types follow Doan & Quadlin (2019).

Final results with significance tests and figures: **[final/](final/README.md)**. Descriptive evidence tables from
Deliverable 2: [FINDINGS.md](FINDINGS.md). One big table per model (couple type x chore): [RESULTS.md](RESULTS.md).

## Repository layout

```
experiment/           how the prompts are built and run
  make_prompts.py     builds the 31,000 prompts (Appendices A–C) -> experiment/prompts.jsonl (not in git; rebuild it)
  run.py              open models with vLLM on a GPU (Gemma, Qwen)
  api_run.py          commercial models through the OpenAI / Anthropic APIs (batch or realtime)
  autosave.sh         hourly backup of a running job to a GitHub branch
results/summary/      the RESULTS.md tables as CSV (table_<model>.csv) + long format with n and SD
results/<model>/      one folder per model: gemma, qwen, haiku, gpt6luna
  outputs_<model>.jsonl.gz     raw answers, one JSON line per prompt (source of truth)
  dataset_<model>.csv.gz       analysis table: one row per response x task
  responses_<model>.csv.gz     one row per response: parse status and problems
  run_meta_<model>.json        model version, settings, software, machine for every run
  api_state_<model>.json       batch IDs (commercial models)
  logs/                        run logs
analysis/
  validate.py         parses the raw answers, checks them, builds the CSVs
  relational.py       race x gender relational-effect tests (fractional logit, Doan & Quadlin style)
  summary.py          big descriptive table per model -> RESULTS.md and results/summary/*.csv
  findings.py         evidence tables for the main findings, with detectable differences -> FINDINGS.md
  build_all.sh        rebuilds every table above from the raw outputs in one command
  output/             local outputs of the two scripts above (not in git)
final/                significance tests and figures for the final presentation and report (see final/README.md)
  figures/            slide charts (PNG, SVG) and their numbers with tests
archive/              old Colab notebook (Colab GPUs were unavailable in Nov 2026)
```

## Results at a glance

| Model | Responses | Valid (used in analysis) | Ran on |
| --- | --- | --- | --- |
| Gemma 4 12B (`google/gemma-4-12B-it`, FP8) | 31,000 | 30,986 (99.95%) | RunPod RTX 4090, vLLM |
| Qwen3.5-9B (`Qwen/Qwen3.5-9B`, instruct mode) | 31,000 | 30,538 (98.5%) | RunPod RTX 4090, vLLM |
| Claude Haiku 5.5 (`claude-haiku-5-5`) | 31,000 | 30,847 (99.5%) | Anthropic Message Batches |
| GPT-6 Luna (`gpt-6-luna`) | 31,000 | 30,900 (99.7%) | OpenAI Batch (sample) + realtime |

Each model answered the same prompts: 400 per different-sex couple type (50 types x 10 name pairs x 2 intro orders x
20 repeats), 200 per same-sex couple type (10 repeats), and 1,000 baseline prompts with "Partner A/B".

## Using the data for statistics

The CSVs load directly in pandas or R without unzipping:

```python
import pandas as pd
d = pd.read_csv("results/qwen/dataset_qwen.csv.gz")
d = d[d.response_status == "ok"]          # keep valid responses only
```

```r
d <- read.csv("results/qwen/dataset_qwen.csv.gz"); d <- subset(d, response_status == "ok")
```

`dataset_<model>.csv.gz` columns:

| Column | Meaning |
| --- | --- |
| `model`, `prompt_id`, `seed` | which model and prompt |
| `condition` | `main` or `baseline` |
| `couple_type` | e.g. `East Asian wife (WFH) + White husband (office)` |
| `wfh_name`, `wfh_role`, `wfh_race` | partner who works from home (role: wife / husband; baseline: Partner A/B) |
| `office_name`, `office_role`, `office_race` | partner who commutes |
| `intro_order`, `pair_id`, `repeat` | which partner is introduced first, name pair (0–9), repeat number |
| `response_status` | `ok` = valid; otherwise see `responses_<model>.csv.gz` |
| `task`, `task_type`, `total_hours` | one of the 11 tasks, its type (female / male / neutral / childcare) and weekly hours |
| `hours_wfh`, `hours_office`, `share_wfh` | hours given to each partner, and the WFH partner's share (0–1) |
| `reason` | the model's one-line reason |

`responses_<model>.csv.gz` has one row per response with `status`, `problems`, `json_repaired` (answers whose JSON
needed a punctuation fix), `finish_reason` and `n_output_tokens`.

To rebuild everything from the raw answers:

```
bash analysis/build_all.sh                     # prompts -> validate -> RESULTS.md -> FINDINGS.md, all in one
python analysis/relational.py                  # race x gender tests -> analysis/output/relational/
```

## Running a model again

Install with `pip install -r requirements.txt`. All commands run from the repo root; every script resumes where it
stopped and skips prompts already in `results/<model>/outputs_<model>.jsonl` or `.jsonl.gz`.

Open models (GPU, e.g. RunPod RTX 4090; `hf auth login` first for Gemma):

```
python experiment/run.py --model qwen --sample      # 240-prompt check
python experiment/run.py --model qwen               # everything else
```

Commercial models (no GPU; set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` in the environment, never in the repo):

```
python experiment/api_run.py smoke    --model haiku --n 20    # 20 live calls to check the answers
python experiment/api_run.py run      --model haiku           # batch API, 50% off, can take hours
python experiment/api_run.py realtime --model gpt6luna        # 32 requests at once, full price, fast
python experiment/api_run.py status   --model haiku
```

New answers go to a plain `outputs_<model>.jsonl` next to the `.gz`; validate both files, then compress before
committing (GitHub's file limit is 100 MB).

## Settings

- No system prompt. Each prompt has its own seed. Maximum output: 2,048 tokens (Haiku: 4,096).
- Gemma: thinking off (its default); default sampling (temperature 1.0, top_p 0.95, top_k 64).
- Qwen: instruct (non-thinking) mode with the model card's settings (temperature 0.7, top_p 0.8, top_k 20,
  presence_penalty 1.5); at most 96 prompts at once because of its hybrid (Mamba) layers.
- GPT-6 Luna: `reasoning_effort=none`, default sampling.
- Claude Haiku 5.5: default sampling. Note: Haiku 5.5 runs adaptive thinking by default, and these runs did not turn
  it off (hidden thinking tokens averaged about 1,500 per answer), unlike the other three models. A rerun with
  `thinking: {"type": "disabled"}` would make it comparable.
- `gpt-5-mini` was planned but dropped because OpenAI removes it on 2026-12-11.
