#!/usr/bin/env bash
# Train, then pick the epoch checkpoint by validation next-action accuracy (not eval_loss).
#
#   scripts/train_and_select.sh NAME [configs/train.json]
#
# eval_loss tracked behaviour badly (v4: loss fell while the agent stopped
# extracting). `webagent select` scores every checkpoint with teacher forcing on
# data/processed/validation.jsonl (greedy exact match of the whole action, then
# action-type accuracy); only the best one is exported to GGUF:
# artifacts/gguf/github-agent-NAME-q8_0.gguf, adapter in artifacts/github-lora-NAME.
# The tasks/eval suite is NOT used for selection, so it stays an honest check.
# Env: TRAINING_PYTHON / PYTHON (default .venv/bin/python).
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?run name, e.g. v9}"
config="${2:-configs/train.json}"
python="${PYTHON:-.venv/bin/python}"
out="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_dir"])' "$config")"

# Checkpoints left by an earlier run would compete in `select` (v18 and v19 both
# picked v17's checkpoint-964). Each run's chosen adapter is already kept in
# artifacts/github-lora-NAME, so the previous run's checkpoints move to $out.prev.
resume="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("resume_from_checkpoint") or "")' "$config")"
if [ -z "$resume" ] && compgen -G "$out/checkpoint-*" > /dev/null; then
  rm -rf "$out.prev" && mkdir -p "$out.prev" && mv "$out"/checkpoint-* "$out.prev"/
fi
TRAINING_PYTHON="${TRAINING_PYTHON:-$python}" bash scripts/train_gpu.sh "$config"
sync  # a host reboot right after training once left zero-filled adapter files

"$python" -m webagent.cli select "$out"/checkpoint-* --output "$out/selection.json"
best="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"])' "$out/selection.json")"

adapter="artifacts/github-lora-$name"
rm -rf "$adapter" && mkdir -p "$adapter"
cp "$best"/adapter_config.json "$best"/adapter_model.safetensors "$adapter"/
for f in "$out"/*.json "$out"/*.txt "$out"/*.jinja; do
  case "$(basename "$f")" in adapter_config.json) ;; *) cp "$f" "$adapter"/ ;; esac
done
PYTHON="$python" bash scripts/export_gguf.sh "$adapter" "artifacts/gguf/github-agent-$name-q8_0.gguf"
sync
echo "selected $best -> artifacts/gguf/github-agent-$name-q8_0.gguf"
