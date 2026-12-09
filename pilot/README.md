# Baseline pilot

Does the split go 50:50 when no one works from home? If it does, working from home is the condition that
creates the differences we study, and keeping it as the default in the main experiment is justified.

This folder is separate from the main experiment. Nothing in `experiment/` or `analysis/` is changed: the pilot
reuses the task list, names and parser from there, and runs with the same runners via `--prompts` and `--outdir`.

## Conditions

4 conditions, each in two versions (with the "short reason" request as in the main experiment, and without it),
10 prompts each: 4 x 2 x 10 = **80 prompts per model**. Working from home with no identity is not repeated:
it is the main experiment's baseline (1,000 responses per model).

| | No identity (Partner A / B) | Gender only ("a wife and a husband", no names) | Gender + race (names) |
|---|---|---|---|
| **Works from home** | main baseline (done) | P4 (husband at home 5, wife at home 5) | main experiment (done) |
| **No one works from home** | P1 | P2 (both intro orders) | P3 (same-race different-sex couples, 5 races x 2 intro orders, name pair 0 of the main experiment) |

- No-WFH prompts drop one sentence from the main template: "{wfh} works from home, and {office} commutes to the office."
- No-reason prompts drop "Give us a short reason too." and the `"reason"` field from the JSON format.
- Race without gender is not run: names carry gender, and writing the race out ("Partner A (Black)") is a different cue from a name.
- Task order is shuffled per prompt, as in the main experiment.

## Run

From the repo root, after `git pull`. `pilot/prompts_pilot.jsonl` is in the repo; to rebuild it:
`python pilot/make_pilot_prompts.py`.

Open models (Jimin, RunPod; same settings as the main runs):

```
python experiment/run.py --model gemma --prompts pilot/prompts_pilot.jsonl --outdir pilot/results/gemma
python experiment/run.py --model qwen  --prompts pilot/prompts_pilot.jsonl --outdir pilot/results/qwen
```

Commercial models (Mei; API keys in environment variables, never in the repo):

```
python experiment/api_run.py realtime --model haiku    --prompts pilot/prompts_pilot.jsonl --outdir pilot/results/haiku
python experiment/api_run.py realtime --model gpt6luna --prompts pilot/prompts_pilot.jsonl --outdir pilot/results/gpt6luna
```

Each run takes a few minutes. Answers already saved are skipped, so a run can be restarted.

Then push the results, as in the main runs (a compressed copy; `.gitignore` excludes `.jsonl`):

```
gzip -kn pilot/results/<model>/outputs_<model>.jsonl
git add pilot/results/<model>
git commit -m "Pilot: <model> outputs"
git pull --rebase && git push
```

## Analyse

```
python pilot/analyze_pilot.py
```

Prints, per model x condition x version, the focal partner's mean share of all chores with its 95% CI and a
one-sample t-test against 50, plus the female-typed and male-typed shares. Focal partner: P1 Partner A,
P2-P4 the husband. Also prints P4 by who works from home, and reason vs no reason.
Writes `pilot/results/summary_pilot.csv` and `pilot/results/responses_pilot.csv`.

**Decision rule.** If the 95% CI of the all-chores share lies within 47-53% for P1, P2 and P3, the split is about
50:50 without WFH. Also check the male-typed share in P2 and P3: if the husband still gets most of it, gender
shapes the split even without WFH. With 10 prompts per cell the CI is about +/-2 to 5 points, enough for a
first check; add repeats only if the answer is unclear.
