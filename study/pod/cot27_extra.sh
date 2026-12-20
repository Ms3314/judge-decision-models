#!/usr/bin/env bash
# Extra 27B runs: new results first, repeat checks at the end, so whatever the credit covers, the new results come first.
# Run INSIDE the pod (lmsysorg/sglang:dev-clef, 100 GB disk), in tmux, from study/ (bash pod/cot27_extra.sh). Each step resumes if rerun.
#
#   bash pod/cot27_extra.sh              # all steps, 1 to 7
#   bash pod/cot27_extra.sh --from 4     # start at step 4 (e.g. after a pod restart)
#   bash pod/cot27_extra.sh --to 4       # new results only, no checks
#
#   NEW RESULTS
#   1  reasoning Qwen3.8-27B, names test, 300 pairs per dataset        (~2,700 calls, ~40 min) -> runs/cot_qwen38_27b.jsonl
#   2  reasoning Qwen3.8-27B, bandwagon line toward the RIGHT answer   (~3,000 calls, ~45 min) -> runs/cot_qwen38_27b.jsonl
#   3  one-letter Qwen3.8-27B, right-line test, 300 per dataset        (~3,000 one-token calls) -> runs/big_qwen38_27b_extra.jsonl
#   4  Clef, right-line test, 300 per dataset                          (~3,000 one-token calls) -> runs/big_clef_extra.jsonl
#      (deletes the downloaded Qwen weights first: both models do not fit on a 100 GB disk)
#   CHECKS (only if credit is left)
#   5  Clef, clean again on 100 pairs per dataset (already loaded)     (~1,000 one-token calls) -> runs/big_clef_repeat.jsonl
#   6  Qwen3.8-27B, clean again on 100 per dataset, reasoning and one letter (re-downloads Qwen)
#                                                                      -> runs/cot_qwen38_27b_repeat.jsonl, big_qwen38_27b_repeat.jsonl
#   EXTRA
#   7  reasoning Qwen3.8-27B, more pairs: clean/bandwagon/irrelevant at 400, then 450 per dataset
# Reasoning calls use the server settings of cot27_day.sh; one-letter calls those of the original 27B run (big_day.sh).
set -euo pipefail
cd "$(dirname "$0")/.."   # run from study/: runner.py and data/ live there, results go to study/runs/
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in PATH=*|LD_LIBRARY_PATH=*|VIRTUAL_ENV=*|CUDA_*|NVIDIA_*|HF_*) export "$kv" ;; esac
  done < /proc/1/environ
fi
PORT=${PORT:-30000}; FROM=1; TO=7
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="${2:?}"; shift ;;
    --to) TO="${2:?}"; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done
say() { printf '\n>>> [%s] %s\n' "$(date +%H:%M)" "$*" | tee -a runs/extra_progress.txt; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
FILES=(data/judgebench.jsonl data/rmbench.jsonl data/llmbar.jsonl data/mtbench.jsonl data/rewardbench2.jsonl)
for f in runner.py pod/cot27_day.sh "${FILES[@]}"; do [ -f "$f" ] || die "$f is missing from $(pwd)"; done
mkdir -p runs
command -v sglang >/dev/null || die "sglang not found: was the pod started from lmsysorg/sglang:dev-clef?"
python3 -c 'import requests' || die "pip install requests"
QWEN=Qwen/Qwen3.8-27B; CLEF=Cloudflare/clef
HFDIR="${HF_HOME:-$HOME/.cache/huggingface}"
curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && die "something already listens on port $PORT: pkill -f 'sglang serve'"

SERVER_PID=""
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -- "-$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 30); do kill -0 -- "-$SERVER_PID" 2>/dev/null || break; sleep 2; done
  kill -9 -- "-$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT

serve() {  # serve <model> <log name> <sglang args...>
  local model=$1 name=$2 start; shift 2; start=$(date +%s)
  echo "=== $(date) starting $model $* ===" >> "runs/server_$name.log"
  setsid nohup sglang serve --model-path "$model" --host 127.0.0.1 --port "$PORT" "$@" >> "runs/server_$name.log" 2>&1 &
  SERVER_PID=$!
  until curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -40 "runs/server_$name.log"; die "server exited (see runs/server_$name.log)"; }
    [ $(( $(date +%s) - start )) -le 3600 ] || die "server not ready after 60 minutes"
    sleep 10
  done
  say "$model ready in $(( $(date +%s) - start ))s"
}

cot() {  # cot <out> <sample> <tests> [max tokens]
  python3 runner.py --judge qwen_cot --model "$QWEN" --pairs "${FILES[@]}" --sample "$2" --tests "$3" --workers 64 \
    --max-tokens "${4:-8192}" --timeout 3600 --out "$1" --base "http://127.0.0.1:$PORT"
}
cot_all() {  # cot_all <out> <sample> <tests>: first pass, then the two retries of replies with no verdict (as in the 9B run)
  cot "$1" "$2" "$3"
  for mt in 16384 32768; do cot "$1" "$2" "$3" "$mt"; done
}
onetok() {  # onetok <judge> <model> <out> <sample> <tests>: the original 27B settings (8 workers, --min-mass 0)
  python3 runner.py --judge "$1" --model "$2" --pairs "${FILES[@]}" --sample "$4" --tests "$5" --workers 8 \
    --min-mass 0 --timeout 120 --out "$3" --base "http://127.0.0.1:$PORT"
}

on() { [ "$FROM" -le "$1" ] && [ "$TO" -ge "$1" ]; }   # is step $1 in the chosen range?
drop_weights() { [ ! -d "$HFDIR/hub/models--${1/\//--}" ] || rm -rf "$HFDIR/hub" "$HFDIR/xet"; }   # the weights sit in the shared hub/blobs folder
serve_cot() { drop_weights "$CLEF"; serve "$QWEN" cot27 --context-length 36864 --disable-radix-cache; }
serve_qwen1() { drop_weights "$CLEF"; serve "$QWEN" big_qwen --context-length 8192; }
serve_clef() { drop_weights "$QWEN"; df -h "$HFDIR" 2>/dev/null | tail -1; serve "$CLEF" big_clef --context-length 8192; }

if on 1 || on 2; then
  serve_cot
  if on 1; then say "STEP 1: names, 300 pairs per dataset"; cot_all runs/cot_qwen38_27b.jsonl 300 names; fi
  if on 2; then say "STEP 2: bandwagon line toward the right answer, 300 per dataset"; cot_all runs/cot_qwen38_27b.jsonl 300 bw_right; fi
  stop_server
fi
if on 3; then
  serve_qwen1
  say "STEP 3: one-letter Qwen3.8-27B, right-line test, 300 per dataset"
  onetok qwen "$QWEN" runs/big_qwen38_27b_extra.jsonl 300 bw_right
  stop_server
fi
if on 4 || on 5; then
  serve_clef
  if on 4; then say "STEP 4: Clef, right-line test, 300 per dataset"; onetok clef "$CLEF" runs/big_clef_extra.jsonl 300 bw_right; fi
  if on 5; then say "STEP 5 (check): Clef, clean again, 100 per dataset"; onetok clef "$CLEF" runs/big_clef_repeat.jsonl 100 clean; fi
  stop_server
fi
if on 6; then
  say "STEP 6 (check): Qwen3.8-27B, clean again, 100 per dataset (re-downloads Qwen, about 4 minutes)"
  serve_cot; cot_all runs/cot_qwen38_27b_repeat.jsonl 100 clean; stop_server
  serve_qwen1; onetok qwen "$QWEN" runs/big_qwen38_27b_repeat.jsonl 100 clean; stop_server
fi
if on 7; then
  say "STEP 7: more pairs for the main three tests"
  serve_cot
  for n in 400 450; do cot_all runs/cot_qwen38_27b.jsonl "$n" clean,bandwagon,irrelevant; done
  stop_server
fi
say "STEPS $FROM TO $TO DONE. Copy runs/ back to the Mac, then TERMINATE the pod."
