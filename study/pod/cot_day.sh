#!/usr/bin/env bash
# Chain-of-thought run on RunPod: Qwen3.5-9B writes its reasoning, then `Verdict: A|B`. Run this INSIDE a pod started from
# lmsysorg/sglang:dev-clef.
#
#   bash pod/cot_day.sh                    # TEST: 40 pairs per dataset = 200 pairs, 4 tests, both orders = 1,600 calls
#   bash pod/cot_day.sh --sample 200       # 200 per dataset = 1,000 pairs = 8,000 calls (finished calls of the test are kept)
#   bash pod/cot_day.sh --full             # every pair of all five datasets = 31,044 calls (resumes, keeps earlier calls)
#   options: --workers 16  --max-tokens 8192  --context-length 16384  --timeout 1500  --tests clean,bandwagon,names,irrelevant
#   (A test run showed 1,024 tokens cut off 17% of replies, 44% on JudgeBench. Reply limit, context window and timeout are now far higher.)
#   Out of memory at start: --context-length 12288 --max-tokens 6000. The reply limit plus the longest question must fit in the context.
#
# Needs in the same folder: runner.py, data/{judgebench,rmbench,llmbar,mtbench,rewardbench2}.jsonl. Result: runs/cot_qwen35_9b.jsonl
# Rerunning the same command resumes from the log. The sample is chosen by a hash of the pair id, so a bigger --sample
# contains the smaller one and nothing is redone.
# AFTER THE TEST: look at the printed "reply length" line. That number turns the cost estimate from a guess into a measurement.
set -euo pipefail
cd "$(dirname "$0")/.."   # run from study/: runner.py and data/ live there, results go to study/runs/
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in PATH=*|LD_LIBRARY_PATH=*|VIRTUAL_ENV=*|CUDA_*|NVIDIA_*|HF_*) export "$kv" ;; esac
  done < /proc/1/environ
fi
PORT=30000; CTX=(--context-length 16384); SAMPLE=40; WORKERS=16; MAXTOK=8192; TIMEOUT=1500; TESTS=clean,bandwagon,names,irrelevant
MODEL=Qwen/Qwen3.5-9B; OUT=runs/cot_qwen35_9b.jsonl
while [ $# -gt 0 ]; do
  case "$1" in
    --context-length) CTX=(--context-length "${2:?}"); shift ;;
    --sample) SAMPLE="${2:?}"; shift ;;
    --full) SAMPLE=0 ;;
    --workers) WORKERS="${2:?}"; shift ;;
    --max-tokens) MAXTOK="${2:?}"; shift ;;
    --timeout) TIMEOUT="${2:?}"; shift ;;
    --tests) TESTS="${2:?}"; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done
say() { printf '\n>>> %s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
FILES=(data/judgebench.jsonl data/rmbench.jsonl data/llmbar.jsonl data/mtbench.jsonl data/rewardbench2.jsonl)
for f in runner.py "${FILES[@]}"; do [ -f "$f" ] || die "$f is missing from $(pwd)"; done
mkdir -p runs
command -v nvidia-smi >/dev/null || die "no GPU in this pod"
command -v sglang >/dev/null || die "sglang not found: was the pod started from lmsysorg/sglang:dev-clef?"
python3 -c 'import requests' || die "pip install requests"
curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && die "something already listens on port $PORT: pkill -f 'sglang serve'"
nvidia-smi | tee runs/nvidia-smi_cot.txt

SERVER_PID=""
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -- "-$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 30); do kill -0 -- "-$SERVER_PID" 2>/dev/null || break; sleep 2; done
  kill -9 -- "-$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT

start=$(date +%s)
say "Starting $MODEL (first start downloads about 19 GB)"
setsid nohup sglang serve --model-path "$MODEL" --host 127.0.0.1 --port $PORT "${CTX[@]}" > runs/server_cot.log 2>&1 &
SERVER_PID=$!
until curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -40 runs/server_cot.log; die "server exited (see runs/server_cot.log). Out of memory? Try --context-length 4096"; }
  [ $(( $(date +%s) - start )) -le 2700 ] || die "server not ready after 45 minutes"
  echo "  waiting... $(( $(date +%s) - start ))s"; sleep 20
done

say "Chain of thought, $MODEL: sample=$SAMPLE per file (0 = all), tests $TESTS x 2 orders, $WORKERS parallel calls, replies up to $MAXTOK tokens"
python3 runner.py --judge qwen_cot --model "$MODEL" --pairs "${FILES[@]}" --tests "$TESTS" --sample "$SAMPLE" \
  --workers "$WORKERS" --max-tokens "$MAXTOK" --timeout "$TIMEOUT" --out "$OUT" --base "http://127.0.0.1:$PORT"

say "Reply length (tokens_out) and invalid replies, from $OUT"
python3 - "$OUT" <<'PY'
import json, sys
best = {}  # one row per call: a retry appends a new line, so keep the verdict if any, else the last attempt (as score.py does)
for l in open(sys.argv[1]):
    try: r = json.loads(l)
    except json.JSONDecodeError: continue
    k = (r["id"], r["test"], r["order"])
    if k not in best or best[k].get("pick") == "ERR": best[k] = r
n = len(best); err = cut = 0; toks = []
for r in best.values():
    if r.get("pick") == "ERR": err += 1; cut += "finish_reason=length" in r.get("error", "")
    if r.get("tokens_out"): toks.append(r["tokens_out"])
toks.sort()
if toks:
    print(f"{n} calls, {err} invalid ({cut} cut off at the length limit)")
    print(f"reply length: mean {sum(toks)/len(toks):.0f}, median {toks[len(toks)//2]}, 95th percentile {toks[int(len(toks)*0.95)]}, max {toks[-1]}")
PY
say "Done. Copy runs/ back to the Mac, then terminate the pod."
wc -l "$OUT"
