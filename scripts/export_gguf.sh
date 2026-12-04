#!/usr/bin/env bash
# Build a single GGUF file for llama.cpp's OpenAI-compatible llama-server.
#
#   scripts/export_gguf.sh ADAPTER_OR_MODEL_DIR OUTPUT.gguf
#
# A LoRA adapter directory (has adapter_config.json) is first merged into its
# base weights on CPU (webagent export); a plain Hugging Face model directory,
# such as the base model snapshot for a baseline, is converted directly.
# Env: PYTHON (needs the train extras plus llama.cpp's gguf-py), LLAMA_CPP
# (llama.cpp checkout with convert_hf_to_gguf.py), GGUF_OUTTYPE (default q8_0),
# KEEP_MERGED=1 to keep the intermediate merged Hugging Face directory.
# The "incorrect regex pattern ... fix_mistral_regex=True" warning during conversion is a
# transformers 4.57.3+ false positive for any locally saved model; do NOT set that flag (it
# swaps in Mistral's pre-tokenizer). v9's GGUF tokenized 134 prompts (~91k tokens)
# identically to the original Qwen tokenizer via llama-server /tokenize.
set -euo pipefail
cd "$(dirname "$0")/.."
source_dir="${1:?adapter or model directory}"
output="${2:?output .gguf path}"
python="${PYTHON:-python}"
llama_cpp="${LLAMA_CPP:-$HOME/llama.cpp}"
outtype="${GGUF_OUTTYPE:-q8_0}"

model_dir="$source_dir"
# Trainer checkpoints (checkpoint-N/) have no tokenizer files; take them from the run directory.
if [ -f "$source_dir/adapter_config.json" ] && [ ! -f "$source_dir/tokenizer_config.json" ]; then
  for f in tokenizer.json tokenizer_config.json vocab.json merges.txt added_tokens.json special_tokens_map.json chat_template.jinja; do
    [ -f "$source_dir/../$f" ] && cp "$source_dir/../$f" "$source_dir/"
  done
fi
if [ -f "$source_dir/adapter_config.json" ]; then
  model_dir="${output%.gguf}-merged"
  rm -rf "$model_dir"
  CUDA_VISIBLE_DEVICES="" "$python" -m webagent.cli export --adapter "$source_dir" --output "$model_dir"
fi
mkdir -p "$(dirname "$output")"
"$python" "$llama_cpp/convert_hf_to_gguf.py" "$model_dir" --outtype "$outtype" --outfile "$output"
if [ "$model_dir" != "$source_dir" ] && [ "${KEEP_MERGED:-0}" != "1" ]; then
  rm -rf "$model_dir"
fi
ls -l "$output"
