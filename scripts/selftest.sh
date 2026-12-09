#!/bin/bash
# Does the harness notice when IT is wrong?
#
# Every failure below produced a false report at some point today. A
# probe that cannot distinguish them will eventually call one the
# other -- "ten cases FAILED" was a stale artifact path, not a broken
# sampler.
. "$(dirname "$0")/harness.sh"

pass=0; fail=0
want() { # $1 label, $2 expected substring, $3 actual
  if [[ "$3" == *"$2"* ]]; then
    echo "  ok    $1"; pass=$((pass+1))
  else
    echo "  FAIL  $1"; echo "        wanted *$2*, got: $3"; fail=$((fail+1))
  fi
}

echo "harness self-test"

# 1. An artifact that does not exist must name the problem.
out=$(artifact zzz-no-such 2>&1 || true)
want "missing artifact is named" "no artifact matching" "$out"

# 2. A real one resolves without being written down.
out=$(artifact qwen2 2>&1 || true)
want "artifact resolves by architecture" ".zeru" "$out"

# 3. No server: must say NO CONNECTION, not FAILED.
stop_server; sleep 1
out=$(ask "hi" 4 "" 8199 2>&1 || true)
want "dead server is distinguished" "NO CONNECTION" "$out"

# 4. A real request must return text.
art=$(artifact qwen2) || exit 1
start_server "$art" 8111 --batch 4 || exit 1
out=$(ask "The capital of France is" 8 "" 8111 || true)
want "a live server returns text" "'" "$out"

# 5. A refusal must be reported as a refusal.
out=$(ask "hi" 999999 "" 8111 2>&1 || true)
want "refusal is distinguished" "REFUSED" "$out"

# 6. A wrong port is a connection failure, not a bad answer.
out=$(ask "hi" 4 "" 8198 2>&1 || true)
want "wrong port is distinguished" "NO CONNECTION" "$out"

stop_server
echo "  ---- $pass passed, $fail failed"
[ "$fail" -eq 0 ]
