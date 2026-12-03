#!/bin/bash
# Rebuild every table from the raw model outputs (results/<model>/outputs_<model>.jsonl.gz).
#   bash analysis/build_all.sh
set -e
cd "$(dirname "$0")/.."
python experiment/make_prompts.py            # experiment/prompts.jsonl (needed to label each answer)
python analysis/validate.py --per-model      # raw JSON -> results/<model>/dataset_<model>.csv.gz, responses_<model>.csv.gz
python analysis/summary.py                   # RESULTS.md + results/summary/table_<model>.csv, by_*.csv
python analysis/findings.py                  # FINDINGS.md + results/summary/findings_*.csv
