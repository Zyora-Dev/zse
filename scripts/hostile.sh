#!/bin/bash
# Input a user will eventually send. Each must be answered, not
# crashed, and the server must still work afterwards.
. "$(dirname "$0")/harness.sh"

art=$(artifact "${1:-qwen2}") || exit 1
start_server "$art" 8111 --batch 4 || exit 1

pass=0; fail=0
want() { # $1 label, $2 expected substring, $3 actual
  if [[ "$3" == *"$2"* ]]; then echo "  ok    $1"; pass=$((pass+1))
  else echo "  FAIL  $1"; echo "          wanted *$2*, got: $3"; fail=$((fail+1)); fi
}
post() { curl -s -m 60 "http://127.0.0.1:8111$1" -H "Content-Type: application/json" -d "$2"; }

want "malformed JSON"     "error" "$(post /v1/completions '{bad')"
want "empty prompt"       "error" "$(post /v1/completions '{"prompt":""}')"
want "unknown route"      "error" "$(post /v1/nope '{}')"
want "oversized request"  "exceeds" "$(post /v1/completions '{"prompt":"hi","max_tokens":999999}')"

# Concurrency: separate files, because twenty background writers
# sharing one redirect once reported "1 of 20 replied".
tmp=$(mktemp -d)
for i in $(seq 1 20); do
  ( post /v1/completions '{"prompt":"The capital of France is","max_tokens":6}' > "$tmp/$i" ) &
done
wait
n=$(grep -l '"text"' "$tmp"/* 2>/dev/null | wc -l | tr -d ' ')
rm -rf "$tmp"
want "20 concurrent replies" "20" "$n"
want "still healthy"     "ok"  "$(curl -s -m 20 http://127.0.0.1:8111/health)"
want "still answering"   "'"   "$(ask 'The capital of France is' 6 '' 8111)"

stop_server
echo "  ---- $pass passed, $fail failed"
[ "$fail" -eq 0 ]
