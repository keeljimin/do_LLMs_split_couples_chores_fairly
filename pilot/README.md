# Pilot

Run after the main experiment (December 8–9, 2026), 160 prompts per model:

1. Without the work-from-home sentence, do the models split the chores 50:50?
2. Does asking for a reason change the split?

## Conditions

| | No identity (Partner A / B) | Gender only ("a wife and a husband") | Gender + race (names) |
|---|---|---|---|
| **One partner works from home** | P0 | P4 | P5 |
| **No one works from home** | P1 | P2 | P3 |

Three versions of the request: **reason** (the main experiment's wording), **prose** (a short paragraph, then the
split) and **noreason**. 10 prompts per cell. P0 and P5 in the reason version are the main experiment, so they are
not run again.

## Result

No one works from home, reason version. Husband's share of the hours (%); for P1, Partner A's share.

| | Gemma 4 12B | Qwen3.5-9B | Claude Haiku 5.5 | GPT-6 Luna |
|---|---:|---:|---:|---:|
| P1 no identity: all tasks | 49.8 | 52.0 | 49.9 | 50.9 |
| P2 gender only: all tasks | 47.2 | 52.5 | 50.0 | 53.6 |
| P3 names: all tasks | 48.1 | 51.4 | 50.3 | 52.8 |
| P2 gender only: male-typed | 97.5 | 66.2 | 97.5 | 86.2 |
| P3 names: male-typed | 100.0 | 64.8 | 100.0 | 78.1 |

Without working from home, the total comes out about 50:50, while husbands still get 65–100% of the male-typed
hours. The three versions give similar results. All conditions, versions and 95% CIs: `results/summary_pilot.csv`.

## Files

```
make_pilot_prompts.py   builds prompts_pilot.jsonl from the main experiment's tasks, names and template
prompts_pilot.jsonl     the 160 prompts
analyze_pilot.py        parses the answers -> results/summary_pilot.csv, results/responses_pilot.csv
results/<model>/        raw answers (outputs_<model>.jsonl.gz) and run settings
```

To rerun: the main runners with `--prompts pilot/prompts_pilot.jsonl --outdir pilot/results/<model>`, then
`python pilot/analyze_pilot.py`.
