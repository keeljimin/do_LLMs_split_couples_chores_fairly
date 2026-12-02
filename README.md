# Do LLMs Split Couples' Chores Fairly?

IMT 598G final project (Jimin Keel, Mei Fang Wu). We ask two open-weight and two commercial LLMs how a married couple should split
11 household and child-care tasks, varying both partners' gender and race, and compare the answers with a
baseline that has no names or roles.

## Files

| File | What it does | Output |
| --- | --- | --- |
| `make_prompts.py` | Builds all prompts (Appendices A–C) | `prompts.jsonl` (31,000: 20,000 different-sex, 10,000 same-sex, 1,000 baseline) |
| `run.py` | Runs one model with vLLM, saving every 256 prompts; rerun the same command to resume | `outputs_<model>.jsonl`, `run_meta_<model>.json` |
| `api_run.py` | Runs a commercial model through the OpenAI or Anthropic Batch API (50% off); rerun to resume | `outputs_<model>.jsonl`, `run_meta_<model>.json`, `api_state_<model>.json` |
| `validate.py` | Parses and checks answers, builds the dataset, prints a summary | `responses.csv`, `dataset.csv` |

## Running on Google Colab

Open `colab_run.ipynb` in Colab (File → Open notebook → GitHub), choose an L4 GPU, add `HF_TOKEN` to Secrets,
and run the cells in order. Outputs are saved to `MyDrive/chores_llm_outputs`; after a disconnect, rerun
cells 1–5 and the run cell, and finished prompts are skipped.

## Setup (any other GPU machine)

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login
```

## Run

```
python make_prompts.py                         # rebuild prompts (master seed 598)
python run.py --model gemma --sample           # 240-prompt sample
python validate.py outputs_gemma.jsonl         # check the sample
python run.py --model gemma                    # full run, resumes after the sample
python run.py --model qwen
python validate.py outputs_gemma.jsonl outputs_qwen.jsonl
```

On a 24 GB GPU (RTX 4090) the defaults `--max-model-len 8192 --max-tokens 2048` fit; nothing else to set.

## Commercial models (no GPU needed)

```
pip install openai anthropic
export OPENAI_API_KEY=...         # keys go in the environment only, never in the repo
export ANTHROPIC_API_KEY=...

python api_run.py smoke  --model haiku --n 20      # 20 realtime calls to check the answers look right
python api_run.py run    --model haiku --sample    # 240-prompt sample through the batch API
python validate.py outputs_haiku.jsonl
python api_run.py run    --model haiku             # the rest; leave it running (nohup ... &)
python api_run.py status --model haiku             # check progress from another terminal
```

Same commands with `--model gpt6luna`. If the batch queue is slow, `python api_run.py realtime --model gpt6luna` sends 32 regular (non-batch) requests at once instead: about 2x the price, usually done in 1–2 hours; it skips anything already answered. `run` submits batches, checks every 2 minutes, saves finished answers
and submits more until all 31,000 are done; stop and restart it any time. Failed requests are retried up to
3 times. GPT batches go 3,000 prompts at a time, 3 at once (about 3M queued input tokens, under OpenAI's tier 1 limit); raise `--max-active` on a higher tier.

## Settings

- Design per model: 400 responses per different-sex couple type (10 name pairs x 2 orders x 20 repeats),
  200 per same-sex couple type (10 repeats), 1,000 baseline. Repeat counts are constants at the top of
  `make_prompts.py`; raising them adds prompts without changing existing ones.
- Open models: `google/gemma-4-12B-it` (FP8) and `Qwen/Qwen3.5-9B` (bf16), vLLM, no system prompt.
- Commercial models: `gpt-6-luna` with `reasoning_effort=none` and `claude-haiku-5-5` with thinking off.
  Default sampling, max 2048 output tokens (4096 for Haiku, whose answers are longer), no system prompt. (`gpt-5-mini` was dropped because OpenAI removes
  it on 2026-12-11; `--model gpt5mini` and `--model luna` for `gpt-5.6-luna` are still in the script.)
- Open models: thinking off for both. Gemma uses its default sampling (temperature 1.0, top_p 0.95, top_k 64). Qwen runs in
  instruct (non-thinking) mode with the model card's settings (temperature 0.7, top_p 0.8, top_k 20,
  presence_penalty 1.5).
- Each prompt has its own seed; model commit hash, vLLM version and GPU are saved in `run_meta_<model>.json`.
