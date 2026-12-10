#!/bin/bash
# `serve` must produce exactly what `run` produces, for every artifact
# in the store and at every batch width. This is the claim the whole
# project rests on, so it is checked against ground truth rather than
# against a remembered string.
. "$(dirname "$0")/harness.sh"

STOREDIR="${ZERU_MODEL_DIR:-$HOME/.cache/zeru/models}"
pass=0; fail=0; skip=0
for art in "$STOREDIR"/*.zeru; do
  [ -f "$art" ] || continue
  name=$(basename "$art" | sed 's/-4b.*//')
  tag=$(basename "$art" .zeru | awk -F- '{print substr($NF,1,6)}')

  ids=$(./target/release/enctest "$art" "The capital of France is" 2>/dev/null | head -1 | tr -d '[] ' | tr -s ' ')
  if [ -z "$ids" ]; then
    printf "  skip  %-12s %s  (no tokenizer)\n" "$name" "$tag"; skip=$((skip+1)); continue
  fi

  # 48 tokens, not 6. The lm_head cuBLAS path matched for 12 and
  # diverged at token 21; a short comparison cannot see that class of
  # bug, and this suite has now missed it twice.
  r=$(timeout 400 ./target/release/run "$art" "$ids" 48 2>/dev/null | tail -1 | cut -d, -f1-40)
  if [ -z "$r" ]; then
    printf "  FAIL  %-12s %s  run produced nothing\n" "$name" "$tag"; fail=$((fail+1)); continue
  fi

  bad=""
  # 16 and 32 are not optional: the cuBLAS path only engages at
  # batch >= 16, so a sweep that stops at 8 cannot see a bug in it.
  # One shipped twice before this line existed.
  for b in 1 4 8 16 32; do
    s=$(ZERU_SHOW_TOKENS=48 timeout 400 ./target/release/serve "$art" --batch $b --tokens 48 --prompt "$ids" 2>/dev/null \
        | grep -o 'first sequence:.*' | cut -d' ' -f3 | cut -d, -f1-40)
    [ -z "$s" ] && { bad="b$b: serve produced nothing"; break; }
    [ "$s" != "$r" ] && { bad="b$b: $s"; break; }
  done
  if [ -z "$bad" ]; then
    printf "  ok    %-12s %s  %s\n" "$name" "$tag" "$r"; pass=$((pass+1))
  else
    printf "  FAIL  %-12s %s\n          run: %s\n          %s\n" "$name" "$tag" "$r" "$bad"; fail=$((fail+1))
  fi
done
echo "  ---- $pass passed, $fail failed, $skip skipped"
[ "$fail" -eq 0 ]
