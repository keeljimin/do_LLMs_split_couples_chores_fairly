#!/bin/bash
# Back up a running model's answers to GitHub every hour, so nothing is lost if the pod dies.
#
#   git config --global credential.helper store          # remember your GitHub token on this pod
#   bash experiment/autosave.sh gemma --once             # first save; asks for username + token once
#   nohup bash experiment/autosave.sh gemma > autosave_gemma.log 2>&1 &   # then every hour
#
# Each save uploads a compressed copy (outputs_<model>.jsonl.gz, plus the run log) to the branch
# autosave-<model>, replacing the previous copy, so the repo does not grow. main is never touched.
#
# To resume on a new pod after a crash: clone the repo, then
#   git fetch origin autosave-gemma && git show origin/autosave-gemma:outputs_gemma.jsonl.gz | gunzip > results/gemma/outputs_gemma.jsonl
# and run the same run.py command again; finished prompts are skipped.
set -u
MODEL=${1:?usage: bash autosave.sh <model> [--once] [seconds between saves]}
ONCE=0; EVERY=3600
for a in "${@:2}"; do
  if [ "$a" = "--once" ]; then ONCE=1; else EVERY=$a; fi
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/results/$MODEL"
DIR="$ROOT/../autosave-$MODEL"
BRANCH="autosave-$MODEL"

if [ ! -d "$DIR/.git" ]; then
  git init -q "$DIR"
  git -C "$DIR" remote add origin "$(git -C "$ROOT" remote get-url origin)"
  git -C "$DIR" checkout -q -b "$BRANCH"
  git -C "$DIR" config user.name "autosave"
  git -C "$DIR" config user.email "autosave@localhost"
fi

save() {
  local f="$SRC/outputs_$MODEL.jsonl"
  if [ ! -f "$f" ]; then echo "[$(date '+%F %T')] no $f yet"; return; fi
  gzip -c "$f" > "$DIR/outputs_$MODEL.jsonl.gz"
  cp "$SRC"/*.log "$SRC"/run_meta_*.json "$DIR"/ 2>/dev/null
  git -C "$DIR" add -A
  local msg="$MODEL autosave $(date '+%F %T'): $(wc -l < "$f") answers"
  if git -C "$DIR" rev-parse -q --verify HEAD >/dev/null; then
    git -C "$DIR" commit -q --amend -m "$msg"
  else
    git -C "$DIR" commit -q -m "$msg"
  fi
  if git -C "$DIR" push -q -f origin "$BRANCH"; then echo "[$(date '+%F %T')] saved: $msg"
  else echo "[$(date '+%F %T')] push failed; will try again next time"; fi
}

save
[ "$ONCE" = 1 ] && exit 0
while true; do
  sleep "$EVERY"
  save
done
