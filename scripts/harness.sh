#!/bin/bash
# Shared harness for the measurement scripts.
#
# Two problems it exists to fix, both of which produced a false report
# that was relayed as fact:
#
#   A hardcoded artifact path. Every script named an artifact by its
#   full file name. The format version is part of that name, so a
#   format bump silently invalidated all of them: the server failed to
#   start and the script reported the ENGINE as broken.
#
#   A probe that could not fail. `curl | python -c 'except: FAILED'`
#   reports the same word for a wrong answer, a dead server and a
#   typo in the URL. Ten FAILEDs looked like a broken sampler and were
#   a stale path.
#
# Source this, then use `artifact`, `start_server` and `ask`.

set -u
# A non-interactive shell does not read the profile, so cargo and any
# other tool installed per-user is missing unless said here.
export PATH="$HOME/.cargo/bin:$PATH"
ZERU_DIR="${ZERU_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
STORE="${ZERU_MODEL_DIR:-$HOME/.cache/zeru/models}"
cd "$ZERU_DIR" || { echo "harness: no $ZERU_DIR" >&2; exit 1; }

# The newest artifact whose name matches $1 (an architecture, or any
# part of the file name). Resolved, never written down: an artifact's
# name carries its format version, and naming one pins a script to a
# version that will not exist after the next bump.
artifact() {
  local want="${1:-}"
  local f
  f=$(ls -t "$STORE"/*"$want"*.zeru 2>/dev/null | head -1)
  if [ -z "$f" ]; then
    echo "harness: no artifact matching '${want}' in $STORE" >&2
    echo "harness: have:" >&2
    ls "$STORE"/*.zeru 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/^/  /' >&2
    return 1
  fi
  echo "$f"
}

# Start a server and WAIT FOR IT, or fail loudly with its log.
# $1 artifact, $2 port, $3.. extra flags.
start_server() {
  local art="$1" port="$2"; shift 2
  local log="/tmp/zeru-harness-$port.log"
  pkill -f "release/serve" 2>/dev/null; sleep 2
  # setsid is Linux-only; nohup + disown detaches well enough on both,
  # and the suite has to run on the Mac that Metal is developed on.
  nohup ./target/release/serve "$art" --port "$port" "$@" \
    </dev/null >"$log" 2>&1 &
  disown
  local i
  for i in $(seq 1 90); do
    # Ask the server, rather than the OS, whether it is listening:
    # ss is Linux-only and lsof needs privileges for other users'
    # sockets. A reply on /v1/models is the thing we actually want.
    curl -s -m 2 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && return 0
    # A dead process will never open the port; say so now rather than
    # after 90 seconds of waiting for something that already failed.
    pgrep -f "release/serve" >/dev/null || break
    sleep 2
  done
  echo "harness: server did not come up on :$port" >&2
  tail -5 "$log" >&2
  return 1
}

# One completion. Prints the text, or a DISTINCT message per failure
# so a dead server is never mistaken for a bad answer.
# $1 prompt, $2 max_tokens, $3 extra JSON, $4 port
ask() {
  local prompt="$1" n="${2:-10}" extra="${3:-}" port="${4:-8111}"
  local body raw
  body=$(ZP="$prompt" ZN="$n" ZX="$extra" python3 -I -c '
import json, os
d = {"model": "m", "prompt": os.environ["ZP"], "max_tokens": int(os.environ["ZN"])}
x = os.environ.get("ZX", "")
if x:
    d.update(json.loads("{" + x.lstrip(",") + "}"))
print(json.dumps(d))')
  raw=$(curl -s -m 180 -w '\n%{http_code}' "http://127.0.0.1:$port/v1/completions" \
        -H "Content-Type: application/json" -d "$body")
  local code="${raw##*$'\n'}" payload="${raw%$'\n'*}"
  case "$code" in
    000) echo "!! NO CONNECTION on :$port"; return 1 ;;
    200|400) ;;
    *)   echo "!! HTTP $code: $(echo "$payload" | head -c 90)"; return 1 ;;
  esac
  ZB="$payload" python3 -I -c '
import json, os, sys
try:
    d = json.loads(os.environ["ZB"])
except Exception as e:
    print("!! NOT JSON: " + str(e)); sys.exit(1)
if "error" in d:
    msg = d["error"].get("message", "?")
    print("!! REFUSED: " + msg); sys.exit(1)
try:
    t = d["choices"][0]["text"]
except Exception:
    print("!! NO TEXT FIELD: " + str(list(d))); sys.exit(1)
if t == "":
    print("!! EMPTY REPLY"); sys.exit(1)
print(repr(t))'
}

stop_server() { pkill -f "release/serve" 2>/dev/null; true; }
