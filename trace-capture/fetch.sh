#!/bin/zsh
cd /Users/a/Projects/aries/trace-capture/model
BASE="https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/resolve/main"
FILES=(config.json tokenizer.json tokenizer_config.json vocab.json merges.txt added_tokens.json special_tokens_map.json model.safetensors.index.json
       model-00001-of-00004.safetensors model-00002-of-00004.safetensors model-00003-of-00004.safetensors model-00004-of-00004.safetensors)
for f in $FILES; do
  for attempt in 1 2 3 4 5; do
    curl -sSL -C - -o "$f" "$BASE/$f" && break
    echo "retry $attempt for $f"; sleep 5
  done
  sz=$(stat -f %z "$f" 2>/dev/null || echo 0)
  echo "got $f ($(echo "scale=2;$sz/1000000000"|bc) GB)"
done
echo "ALL_FILES_DONE"
