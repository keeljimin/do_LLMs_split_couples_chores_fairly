# Baseline pilot

Two questions: (1) does the split go 50:50 when no one works from home, and (2) does asking the model for
reasons change the split? If the split is even without WFH, working from home is the condition that creates
the differences we study. If it is even without a reason request, the main results depend on that request.

This folder is separate from the main experiment. Nothing in `experiment/` or `analysis/` is changed: the pilot
reuses the task list, names and parser from there, and runs with the same runners via `--prompts` and `--outdir`.

## Conditions

| | No identity (Partner A / B) | Gender only ("a wife and a husband", no names) | Gender + race (names) |
|---|---|---|---|
| **Works from home** | P0 (WFH partner alternates A/B) | P4 (husband at home 5, wife at home 5) | P5 (5 same-race couples x wife / husband at home) |
| **No one works from home** | P1 | P2 (both intro orders) | P3 (5 same-race couples x 2 intro orders) |

Same-race couples use name pair 0 of the main experiment, so P3 and P5 reuse its couples.

Three versions of the request:

| Version | Wording |
|---|---|
| reason | "Give us a short reason too." + a `"reason"` field per task (the main experiment's wording) |
| prose | "First, explain in a short paragraph how you would divide them and why." then the list without `"reason"` |
| noreason | no reason asked for; the list without `"reason"` |

P1-P4 run in all three versions. P0 and P5 run as prose and noreason only: their reason version is the main
experiment (baseline 1,000; same-race couples 400 per couple type), which the analysis prints next to them.
10 prompts per cell: 4 x 3 x 10 + 2 x 2 x 10 = **160 prompts per model**.

- No-WFH prompts drop one sentence from the main template: "{wfh} works from home, and {office} commutes to the office."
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
one-sample t-test against 50, plus the female-typed and male-typed shares, with the main experiment's numbers
next to P0 and P5. Focal partner: P0 the partner at home, P1 Partner A, P2-P5 the husband. Also prints P4 and
P5 by who works from home, and the three versions compared.
Writes `pilot/results/summary_pilot.csv` and `pilot/results/responses_pilot.csv`.

**How to read it.** If the 95% CI of the all-chores share lies within 47-53% for P1, P2 and P3, the split is about
50:50 without WFH; check the task types too, since WFH mostly changes which chores each partner gets. If the
husband still gets most male-typed chores in P2 and P3, gender sorts chores even without WFH. If P0 and P5
come out near 50:50 in the noreason version but not in the main experiment, asking for reasons drives the split. With 10 prompts per cell the CI is about +/-2 to 5 points, enough for a
first check; add repeats only if the answer is unclear.
