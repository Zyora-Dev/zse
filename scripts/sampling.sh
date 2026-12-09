#!/bin/bash
# Sampling properties. Asserts behaviour, not a specific string, so it
# survives a model change and still catches a broken sampler.
. "$(dirname "$0")/harness.sh"

art=$(artifact "${1:-qwen2}") || exit 1
echo "sampling: $(basename "$art")"
start_server "$art" 8111 --batch 4 || exit 1

g=$(ask "The capital of France is" 10 "" 8111) || { echo "$g"; stop_server; exit 1; }
t0=$(ask "The capital of France is" 10 ',"temperature":0.0' 8111)
k1=$(ask "The capital of France is" 10 ',"temperature":1.0,"top_k":1' 8111)
k2=$(ask "The capital of France is" 10 ',"temperature":2.0,"top_k":1' 8111)
p0=$(ask "The capital of France is" 10 ',"temperature":1.5,"top_p":0.001' 8111)
a=$(ask "The capital of France is" 10 ',"temperature":1.0,"seed":42' 8111)
b=$(ask "The capital of France is" 10 ',"temperature":1.0,"seed":42' 8111)
w1=$(ask "The capital of France is" 10 ',"temperature":1.0,"top_p":0.5,"seed":5' 8111)
w2=$(ask "The capital of France is" 10 ',"temperature":1.0,"top_p":1.0,"seed":5' 8111)
stop_server

pass=0; fail=0
is() { if [ "$2" = "$3" ]; then echo "  ok    $1"; pass=$((pass+1));
       else echo "  FAIL  $1"; echo "          $2"; echo "          $3"; fail=$((fail+1)); fi }
isnt() { if [ "$2" != "$3" ]; then echo "  ok    $1"; pass=$((pass+1));
         else echo "  FAIL  $1 (both: $2)"; fail=$((fail+1)); fi }

# Greedy is a separate kernel branch, so these must be bit-identical.
is   "temperature 0 is greedy"        "$g"  "$t0"
# One candidate leaves nothing to sample, at any temperature.
is   "top_k=1 is greedy at T=1"       "$g"  "$k1"
is   "top_k=1 is greedy at T=2"       "$g"  "$k2"
# A nucleus of ~one token is the same thing.
is   "top_p=0.001 is greedy"          "$g"  "$p0"
# A seed must reproduce.
is   "a seed reproduces"              "$a"  "$b"
# And sampling must actually sample.
isnt "sampling differs from greedy"   "$a"  "$g"
isnt "top_p changes the output"       "$w1" "$w2"
echo "  ---- $pass passed, $fail failed"
[ "$fail" -eq 0 ]
