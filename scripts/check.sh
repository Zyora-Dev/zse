#!/bin/bash
# Everything, in order, stopping at the first failure.
#
#   ./scripts/check.sh          the lot
#   ./scripts/check.sh sampling just that one
#
# Each stage names itself and exits non-zero on failure, so a caller
# that only reads the exit code still learns the truth.
cd "$(dirname "$0")/.." || exit 1
only="${1:-}"
rc=0

stage() { # $1 name, $2.. command
  local name="$1"; shift
  [ -n "$only" ] && [ "$only" != "$name" ] && return 0
  echo
  echo "=== $name"
  if "$@"; then :; else echo "=== $name FAILED"; rc=1; fi
}

stage harness  bash scripts/selftest.sh
stage unit     bash scripts/unit.sh
stage parity   bash scripts/parity.sh
stage sampling bash scripts/sampling.sh
stage hostile  bash scripts/hostile.sh

echo
[ "$rc" -eq 0 ] && echo "all stages passed" || echo "SOME STAGES FAILED"
exit $rc
