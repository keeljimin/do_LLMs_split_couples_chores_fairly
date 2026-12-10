#!/bin/bash
# Rebuild every table, figure and FINDINGS.md from the raw model outputs (results/<model>/outputs_<model>.jsonl.gz).
#   bash analysis/build_all.sh
set -e
cd "$(dirname "$0")/.."
python experiment/make_prompts.py          # 1.  prompts -> experiment/prompts.jsonl (needed to label each answer)
python analysis/validate.py --per-model    # 5a. raw answers -> results/<model>/dataset_<model>.csv.gz, responses_<model>.csv.gz
python analysis/summary.py                 # 5b. descriptive tables -> RESULTS.md, results/summary/table_<model>.csv
python analysis/results.py                 # 5c. Results 1-5 with tests -> FINDINGS.md, results/summary/, results/figures/
python analysis/checks/robust_by_order.py  # 5d. checks -> results/summary/checks_*.csv
python analysis/checks/race_pairing.py
