#!/bin/bash
# The unit tests, with a floor.
#
# `grep "^test result" | awk {sum}` reports "0 passed, 0 failed" when
# the test binary does not compile, and 0 failures reads as success.
# That is how a broken build passed a green suite. A count below the
# floor is a failure, whatever the failure column says.
cd "$(dirname "$0")/.." || exit 1
# A non-interactive shell does not read the profile that puts cargo on
# PATH, so the script saw "cargo: command not found", captured it as
# output, parsed zero tests from it, and -- before the floor existed --
# reported "0 passed, 0 failed" as a pass.
export PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null || { echo "  cargo not on PATH"; exit 1; }
FLOOR="${ZERU_TEST_FLOOR:-140}"

out=$(cargo test --release 2>&1)
if echo "$out" | grep -qE "^error(\[|:)"; then
  echo "  build failed:"
  echo "$out" | grep -E "^error" -A4 | head -12 | sed 's/^/    /'
  exit 1
fi
# Plain command substitution, not a process-substitution read: the
# latter can leave the variables empty depending on how the shell was
# invoked, and empty reads as zero, which reads as "no failures".
counts=$(echo "$out" | grep -E "^test result" | awk '{s+=$4; fl+=$6} END {print s+0, fl+0}')
p=$(echo "$counts" | cut -d" " -f1)
f=$(echo "$counts" | cut -d" " -f2)
echo "  $p passed, $f failed (floor $FLOOR)"
[ "$f" -eq 0 ] || exit 1
[ "$p" -ge "$FLOOR" ] || { echo "  only $p tests ran; expected at least $FLOOR"; exit 1; }
