#!/usr/bin/env bash
# Chain-of-thought run for the 27B backbone on RunPod: Qwen3.8-27B writes its reasoning, then `Verdict: A|B`.
# Same prompt, cues, parsing and log format as the 9B reasoning run (cot_day.sh -> runner.py --judge qwen_cot).
# Run INSIDE a pod started from lmsysorg/sglang:dev-clef (the image used for the 27B pair), 100 GB container disk.
# Card: H100 NVL 94 GB (the card of the 27B pair). If none is free: H200 141 GB. 80 GB cards work with --workers 32.
#
#   bash pod/cot27_day.sh --timing         # step 1: 200 calls (20 pairs per dataset, clean, both orders). Prints the speed and
#                                      #         the hours and dollars of step 2 at --price. Stops there; keep the pod.
#   bash pod/cot27_day.sh --full           # step 2: every pair, 4 tests, both orders, then retries replies cut off before a
#                                      #         verdict at 16,384 and 32,768 tokens (as in the 9B run). Resumes if stopped.
#   bash pod/cot27_day.sh --sample 200     # a smaller step 2 (200 pairs per dataset); a later --full keeps these calls
#
# Flags: --workers N (64)  --price P (3.19, the pod's $/hr, for the estimate only)  --tests a,b (clean,bandwagon,names,irrelevant)
#        --max-tokens N (8192, first pass)  --context-length N (36864)  --timeout S (3600)  --mem-frac F (e.g. 0.85 if out of memory)
#        --no-retry (skip the 16,384 / 32,768 passes)
# Needs in the same folder: runner.py and data/{judgebench,rmbench,llmbar,mtbench,rewardbench2}.jsonl.
# Result: runs/cot_qwen38_27b.jsonl (+ server and GPU logs in runs/). Copy runs/ back to the Mac, then TERMINATE the pod.
set -euo pipefail
cd "$(dirname "$0")/.."   # run from study/: runner.py and data/ live there, results go to study/runs/
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in PATH=*|LD_LIBRARY_PATH=*|VIRTUAL_ENV=*|CUDA_*|NVIDIA_*|HF_*) export "$kv" ;; esac
  done < /proc/1/environ
fi
PORT=30000; CTX=36864; SAMPLE=""; WORKERS=64; MAXTOK=8192; TIMEOUT=3600; TESTS=clean,bandwagon,names,irrelevant
TIMING=0; RETRY=1; PRICE=3.19; MEMFRAC=""
MODEL=Qwen/Qwen3.8-27B; OUT=runs/cot_qwen38_27b.jsonl
while [ $# -gt 0 ]; do
  case "$1" in
    --timing) TIMING=1 ;;
    --full) SAMPLE=0 ;;
    --sample) SAMPLE="${2:?}"; shift ;;
    --workers) WORKERS="${2:?}"; shift ;;
    --price) PRICE="${2:?}"; shift ;;
    --tests) TESTS="${2:?}"; shift ;;
    --max-tokens) MAXTOK="${2:?}"; shift ;;
    --context-length) CTX="${2:?}"; shift ;;
    --timeout) TIMEOUT="${2:?}"; shift ;;
    --mem-frac) MEMFRAC="${2:?}"; shift ;;
    --no-retry) RETRY=0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done
say() { printf '\n>>> %s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
[ "$TIMING" = 1 ] || [ -n "$SAMPLE" ] || die "say what to run: --timing first, then --full (or --sample N)"
FILES=(data/judgebench.jsonl data/rmbench.jsonl data/llmbar.jsonl data/mtbench.jsonl data/rewardbench2.jsonl)
for f in runner.py "${FILES[@]}"; do [ -f "$f" ] || die "$f is missing from $(pwd)"; done
mkdir -p runs
command -v nvidia-smi >/dev/null || die "no GPU in this pod"
command -v sglang >/dev/null || die "sglang not found: was the pod started from lmsysorg/sglang:dev-clef?"
python3 -c 'import requests' || die "pip install requests"
curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && die "something already listens on port $PORT: pkill -f 'sglang serve'"
nvidia-smi | tee runs/nvidia-smi_cot27.txt
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ "${VRAM_MB:-0}" -ge 79000 ] || die "this GPU has ${VRAM_MB} MB. Qwen3.8-27B needs 80 GB or more (H100 NVL 94 GB best). Terminate the pod."
if [ "$VRAM_MB" -lt 90000 ] && [ "$WORKERS" -gt 32 ]; then
  echo "80 GB card: lowering --workers from $WORKERS to 32 to leave room for long replies"; WORKERS=32
fi
HFDIR="${HF_HOME:-$HOME/.cache/huggingface}"; mkdir -p "$HFDIR"
FREE_GB=$(df -Pk "$HFDIR" | awk 'NR==2{print int($4/1048576)}')
CACHED_GB=$(du -sk "$HFDIR" 2>/dev/null | awk '{print int($1/1048576)}')
echo "free disk: ${FREE_GB} GB, already downloaded: ${CACHED_GB:-0} GB"
[ "$FREE_GB" -ge 70 ] || [ "${CACHED_GB:-0}" -ge 50 ] || [ "${SKIP_DISK_CHECK:-0}" = 1 ] || die "only ${FREE_GB} GB free. The model is about 56 GB: recreate the pod with a 100 GB container disk."

SERVER_PID=""
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -- "-$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 30); do kill -0 -- "-$SERVER_PID" 2>/dev/null || break; sleep 2; done
  kill -9 -- "-$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT

T0=$(date +%s)
start=$(date +%s)
extra=(); [ -n "$MEMFRAC" ] && extra=(--mem-fraction-static "$MEMFRAC")
echo "=== $(date) starting $MODEL ===" >> runs/server_cot27.log   # appended, never overwritten
say "Starting $MODEL (first start downloads about 56 GB: 10 to 25 minutes)"
# --disable-radix-cache: this hybrid model reserves 5 state-cache slots per request with prefix caching on, which caps an
# H100 NVL at 14 parallel requests; with it off the cost is 1 slot, so all --workers requests run at once.
setsid nohup sglang serve --model-path "$MODEL" --host 127.0.0.1 --port $PORT --context-length "$CTX" --disable-radix-cache ${extra[@]+"${extra[@]}"} >> runs/server_cot27.log 2>&1 &
SERVER_PID=$!
until curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -40 runs/server_cot27.log; die "server exited (see runs/server_cot27.log). Out of memory? Try --mem-frac 0.85 or --context-length 20480"; }
  [ $(( $(date +%s) - start )) -le 3600 ] || die "server not ready after 60 minutes"
  echo "  waiting... $(( $(date +%s) - start ))s"; sleep 20
done
say "Server ready in $(( $(date +%s) - start ))s"

run() {  # run <out> <max tokens> <runner args...>
  local out=$1 maxtok=$2; shift 2
  python3 runner.py --judge qwen_cot --model "$MODEL" --pairs "${FILES[@]}" --tests "$TESTS" --workers "$WORKERS" \
    --max-tokens "$maxtok" --timeout "$TIMEOUT" --out "$out" --base "http://127.0.0.1:$PORT" "$@"
}

report() {  # report <log> [seconds] : calls, invalid, reply length, thinking check; with seconds also the speed
  python3 - "$@" <<'PY'
import json, sys
best = {}  # one row per call: a retry appends a new line, so keep the verdict if any, else the last attempt (as score.py does)
for l in open(sys.argv[1]):
    try: r = json.loads(l)
    except json.JSONDecodeError: continue
    k = (r["id"], r["test"], r["order"])
    if k not in best or best[k].get("pick") == "ERR": best[k] = r
rows = list(best.values()); n = len(rows)
err = [r for r in rows if r.get("pick") == "ERR"]
cut = sum("finish_reason=length" in r.get("error", "") for r in err)
toks = sorted(r["tokens_out"] for r in rows if r.get("tokens_out"))
think = sum("<think>" in (r.get("raw") or "") for r in rows)
print(f"{n} calls, {len(err)} invalid ({cut} cut off at the length limit, {len(err) - cut} other)")
if toks:
    print(f"reply length: mean {sum(toks)/len(toks):.0f}, median {toks[len(toks)//2]}, 95th percentile {toks[int(len(toks)*0.95)]}, max {toks[-1]} tokens")
print(f"replies containing <think> (must be 0; thinking mode is off): {think}")
if len(sys.argv) > 2 and toks:
    secs = float(sys.argv[2]); print(f"speed: {n/secs:.2f} calls/s, {sum(toks)/secs:.0f} generated tokens/s")
PY
}

if [ "$TIMING" = 1 ]; then
  TOUT=runs/cot27_timing.jsonl; rm -f "$TOUT"
  say "TIMING: 20 pairs per dataset, clean, both orders = 200 calls, $WORKERS parallel"
  t1=$(date +%s.%N)
  run "$TOUT" "$MAXTOK" --sample 20 --tests clean
  t2=$(date +%s.%N)
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  SECS=$(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.1f", b-a}')
  say "TIMING RESULT (copy this to Claude)"
  echo "card: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), GPU memory in use ${MEM} MB of ${VRAM_MB} MB, workers $WORKERS"
  report "$TOUT" "$SECS"
  NPAIRS=$(cat "${FILES[@]}" | grep -c .)
  NTESTS=$(echo "$TESTS" | awk -F, '{print NF}')
  CALLS=$(( NPAIRS * NTESTS * 2 ))
  awk -v c="$CALLS" -v n=200 -v s="$SECS" -v p="$PRICE" 'BEGIN{
    h = c / (n / s) / 3600;
    printf "step 2 (--full): %d calls, about %.1f hours at this speed, about $%.0f at $%.2f/hr\n", c, h, h * p, p;
    printf "add about 10%% for the retries of cut-off replies and the bandwagon and irrelevant prompts being longer\n" }'
  echo "The timing calls are all clean and come from JudgeBench to RewardBench 2; the full run's mix is similar."
  echo "Do NOT terminate the pod if you want step 2 now: run  bash pod/cot27_day.sh --full  (the model is already downloaded)."
  exit 0
fi

say "Chain of thought, $MODEL: sample=$SAMPLE per file (0 = all), tests $TESTS x 2 orders, $WORKERS parallel, replies up to $MAXTOK tokens"
run "$OUT" "$MAXTOK" --sample "$SAMPLE"
if [ "$RETRY" = 1 ]; then
  for mt in 16384 32768; do
    [ "$mt" -gt "$MAXTOK" ] || continue
    say "Retry: calls with no verdict yet, replies up to $mt tokens (finished calls are skipped)"
    run "$OUT" "$mt" --sample "$SAMPLE" --workers "$(( WORKERS < 16 ? WORKERS : 16 ))"
  done
fi
say "Result, from $OUT"
report "$OUT"
say "Done in $(( ($(date +%s) - T0) / 60 )) minutes. Copy runs/ back to the Mac, then TERMINATE the pod."
wc -l "$OUT"
