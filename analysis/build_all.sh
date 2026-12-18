#!/bin/bash
# Rebuild every table, figure and FINDINGS.md from the stored answers (results/<model>/outputs_<model>.jsonl.gz).
#   bash analysis/build_all.sh
set -e
cd "$(dirname "$0")/.."
python experiment/make_prompts.py          # 1. prompts (labels for each answer)
python analysis/validate.py --per-model    # 3. answers -> results/<model>/dataset_<model>.csv.gz, responses_<model>.csv.gz
python analysis/summary.py                 # 4. RESULTS.md, results/summary/table_<model>.csv
python analysis/results.py                 # 5. FINDINGS.md, results/summary/results_tests.csv, results/figures/
python analysis/reasons.py                 # 6. exploratory: reasons for auto repairs -> results/figures/r6
python analysis/checks/robust_by_order.py  # 7. checks -> results/summary/checks_*.csv
python analysis/checks/race_pairing.py
