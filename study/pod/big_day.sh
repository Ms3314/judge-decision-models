#!/usr/bin/env bash
# 27B pair on RunPod: Clef (Qwen3.8-27B + decision head) vs Qwen3.8-27B. Run INSIDE a pod started from
# lmsysorg/sglang:dev-clef on an H100 NVL (94 GB) or another card with 94 GB or more. Container disk 200 GB.
#
#   bash pod/big_day.sh --timing            # step 1: 100 calls per model, prints calls/s, GPU memory and the cost of step 2. Stops there.
#   bash pod/big_day.sh                     # step 2: 300 pairs per dataset, 4 tests, both orders, both models
#   bash pod/big_day.sh --sample 150        # a smaller step 2
#   bash pod/big_day.sh --tests clean,bandwagon
#
# Flags: --min-mass M (Qwen: A+B mass below M = invalid; default 0.5, the 9B rule; 0 = always compare A with B)  --only clef|qwen (with --timing: just that model)  --timing  --sample N (300)  --workers N (8)  --tests a,b (clean,bandwagon,names,irrelevant)  --tag T (big)
#        --context-length N (8192)  --mem-frac F (passes --mem-fraction-static F to sglang; try 0.85 if it runs out of memory)
# Needs in the same folder: runner.py and data/*.jsonl (all five files). Results land in runs/.
# Clef first, then Qwen3.8-27B. Rerunning resumes from the logs (finished calls are skipped).
# Models are about 54 GB each: the first start downloads them (10 to 25 minutes each).
set -euo pipefail
cd "$(dirname "$0")/.."   # run from study/: runner.py and data/ live there, results go to study/runs/
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in PATH=*|LD_LIBRARY_PATH=*|VIRTUAL_ENV=*|CUDA_*|NVIDIA_*|HF_*) export "$kv" ;; esac
  done < /proc/1/environ
fi
MINMASS=0.5; ONLY=""; PORT=30000; CTX=8192; SAMPLE=300; WORKERS=8; TIMING=0; TESTS=clean,bandwagon,names,irrelevant; TAG=big; MEMFRAC=""
CLEF_MODEL=Cloudflare/clef; QWEN_MODEL=Qwen/Qwen3.8-27B
while [ $# -gt 0 ]; do
  case "$1" in
    --timing) TIMING=1 ;;
    --min-mass) MINMASS="${2:?}"; shift ;;
    --only) ONLY="${2:?}"; shift ;;   # clef or qwen: run just one model
    --sample) SAMPLE="${2:?}"; shift ;;
    --workers) WORKERS="${2:?}"; shift ;;
    --tests) TESTS="${2:?}"; shift ;;
    --tag) TAG="${2:?}"; shift ;;
    --context-length) CTX="${2:?}"; shift ;;
    --mem-frac) MEMFRAC="${2:?}"; shift ;;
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
nvidia-smi | tee runs/nvidia-smi_${TAG}.txt
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
[ "${VRAM_MB:-0}" -ge 90000 ] || die "this GPU has ${VRAM_MB} MB. The 27B models need about 90 GB or more (H100 NVL 94 GB, RTX PRO 6000 96 GB, H200 141 GB). Terminate the pod and pick another card."
HFDIR="${HF_HOME:-$HOME/.cache/huggingface}"; mkdir -p "$HFDIR"
FREE_GB=$(df -Pk "$HFDIR" | awk 'NR==2{print int($4/1048576)}')
echo "free disk for model downloads: ${FREE_GB} GB"
CACHED_GB=$(du -sk "$HFDIR" 2>/dev/null | awk '{print int($1/1048576)}'); echo "already downloaded: ${CACHED_GB:-0} GB"
[ "$FREE_GB" -ge 120 ] || [ "${CACHED_GB:-0}" -ge 100 ] || [ "${SKIP_DISK_CHECK:-0}" = 1 ] || die "only ${FREE_GB} GB free. Two 27B models need about 110 GB: recreate the pod with a 200 GB container disk."

SERVER_PID=""
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  kill -- "-$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 30); do kill -0 -- "-$SERVER_PID" 2>/dev/null || break; sleep 2; done
  kill -9 -- "-$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
}
trap stop_server EXIT

serve() {  # serve <name> <model>
  local name=$1 model=$2 start; start=$(date +%s)
  local extra=(); [ -n "$MEMFRAC" ] && extra=(--mem-fraction-static "$MEMFRAC")
  echo "=== $(date) starting $model ===" >> "runs/server_${TAG}_$name.log"   # server logs are appended, never overwritten
  say "Starting $model (first start downloads about 54 GB)"
  setsid nohup sglang serve --model-path "$model" --host 127.0.0.1 --port $PORT --context-length "$CTX" ${extra[@]+"${extra[@]}"} >> "runs/server_${TAG}_$name.log" 2>&1 &
  SERVER_PID=$!
  until curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -40 "runs/server_${TAG}_$name.log"; die "$name server exited (see runs/server_${TAG}_$name.log). Out of memory? Try --mem-frac 0.85 or --context-length 4096"; }
    [ $(( $(date +%s) - start )) -le 3600 ] || die "$name not ready after 60 minutes"
    echo "  waiting... $(( $(date +%s) - start ))s"; sleep 20
  done
  say "$name server ready in $(( $(date +%s) - start ))s"
}

run() {  # run <judge> <model> <out> <runner args...>
  local judge=$1 model=$2 out=$3; shift 3
  python3 runner.py --judge "$judge" --model "$model" --workers "$WORKERS" --min-mass "$MINMASS" --out "runs/$out.jsonl" --base "http://127.0.0.1:$PORT" "$@"
}

peak_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# Timing: 50 JudgeBench pairs, clean, both orders = 100 calls. Prints calls/s and GPU memory in use.
SUMMARY=()
timing() {  # timing <name> <judge> <model>
  local name=$1 judge=$2 model=$3 log="runs/${TAG}_timing_$1.txt" t0 t1 mem calls rate
  rm -f "runs/${TAG}_timing_$name.jsonl"
  t0=$(date +%s.%N)
  run "$judge" "$model" "${TAG}_timing_$name" --pairs data/judgebench.jsonl --limit 50 --tests clean | tee "$log"
  t1=$(date +%s.%N)
  mem=$(peak_mem)
  calls=$(grep -c . "runs/${TAG}_timing_$name.jsonl")
  rate=$(awk -v n="$calls" -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", n/(b-a)}')
  SUMMARY+=("$name: $calls calls, $rate calls/s with $WORKERS workers, GPU memory in use ${mem} MB of ${VRAM_MB} MB")
}

PAIRS_PER_FILE=$SAMPLE
NTESTS=$(echo "$TESTS" | awk -F, '{print NF}')
CALLS_PER_MODEL=$(( PAIRS_PER_FILE * ${#FILES[@]} * NTESTS * 2 ))

if [ "$TIMING" = 1 ]; then
  if [ "$ONLY" != qwen ]; then serve clef "$CLEF_MODEL";  timing clef  clef  "$CLEF_MODEL";  stop_server; fi
  if [ "$ONLY" != clef ]; then serve qwen "$QWEN_MODEL";  timing qwen  qwen  "$QWEN_MODEL";  stop_server; fi
  say "TIMING RESULT (copy this to Claude)"
  printf '%s\n' "${SUMMARY[@]}"
  echo "Step 2 as set (--sample $SAMPLE, tests $TESTS): about $CALLS_PER_MODEL calls per model, $((2 * CALLS_PER_MODEL)) in all."
  for line in "${SUMMARY[@]}"; do
    r=$(echo "$line" | sed -E 's/.*, ([0-9.]+) calls\/s.*/\1/')
    awk -v r="$r" -v n="$CALLS_PER_MODEL" 'BEGIN{ if (r>0) printf "  at %.2f calls/s: %.0f minutes of calls for that model\n", r, n/r/60 }'
  done
  echo "Add about 15 to 25 minutes per model for download and loading (first time only). Price = hours x the pod's hourly rate."
  echo "If memory use is near ${VRAM_MB} MB or a server died, say so before step 2. Do NOT terminate the pod yet if you want to run step 2 now."
  exit 0
fi

serve clef "$CLEF_MODEL"
say "Clef: 5 files, $SAMPLE pairs each, tests $TESTS x 2 orders (about $CALLS_PER_MODEL calls)"
run clef "$CLEF_MODEL" "${TAG}_clef" --pairs "${FILES[@]}" --tests "$TESTS" --sample "$SAMPLE"
stop_server
serve qwen "$QWEN_MODEL"
say "Qwen3.8-27B: same pairs"
run qwen "$QWEN_MODEL" "${TAG}_qwen38_27b" --pairs "${FILES[@]}" --tests "$TESTS" --sample "$SAMPLE"
say "Done. Copy runs/ back to the Mac, then TERMINATE the pod."
wc -l runs/"${TAG}"_clef.jsonl runs/"${TAG}"_qwen38_27b.jsonl
