#!/bin/zsh
cd /Users/a/Projects/aries/trace-capture/model-olmoe
BASE="https://huggingface.co/mlx-community/OLMoE-1B-7B-0125-Instruct-4bit/resolve/main"
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
  for a in 1 2 3 4 5; do
    curl -sSL -C - -o "$f" "$BASE/$f" && break
    echo "retry $a $f"; sleep 5
  done
  echo "got $f ($(stat -f %z $f 2>/dev/null) bytes)"
done
echo "OLMOE_DONE"
