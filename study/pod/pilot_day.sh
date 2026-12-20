#!/usr/bin/env bash
# Pilot on RunPod: run this INSIDE a pod started from lmsysorg/sglang:dev-clef.
#
#   bash pod/pilot_day.sh [--context-length 8192] [--sample 300] [--workers 4]
#   bash pod/pilot_day.sh --full   # all five datasets, no sampling; same output files, so pilot calls are not redone
#   bash pod/pilot_day.sh --full --tag followup --tests bw_answer,bw_right,bw50,bw70,bw99   # follow-up bandwagon versions -> runs/followup_*.jsonl
#
# Needs in the same folder: runner.py, data/judgebench.jsonl, data/rmbench.jsonl. Results land in runs/.
# Clef-flash first, then Qwen3.5-9B. Rerunning the script resumes from the logs (finished calls are skipped).
set -euo pipefail
cd "$(dirname "$0")/.."   # run from study/: runner.py and data/ live there, results go to study/runs/
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' kv; do
    case "$kv" in PATH=*|LD_LIBRARY_PATH=*|VIRTUAL_ENV=*|CUDA_*|NVIDIA_*|HF_*) export "$kv" ;; esac
  done < /proc/1/environ
fi
PORT=30000; CTX=(--context-length 8192); SAMPLE=300; WORKERS=4; FULL=0; TESTS=clean,bandwagon,names,irrelevant; TAG=pilot
while [ $# -gt 0 ]; do
  case "$1" in
    --context-length) CTX=(--context-length "${2:?}"); shift ;;
    --sample) SAMPLE="${2:?}"; shift ;;
    --workers) WORKERS="${2:?}"; shift ;;
    --full) FULL=1 ;;
    --tests) TESTS="${2:?}"; shift ;;
    --tag) TAG="${2:?}"; shift ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
  shift
done
say() { printf '\n>>> %s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }
FILES=(data/judgebench.jsonl data/rmbench.jsonl)
[ "$FULL" = 1 ] && { FILES+=(data/llmbar.jsonl data/mtbench.jsonl data/rewardbench2.jsonl); SAMPLE=0; }
for f in runner.py "${FILES[@]}"; do [ -f "$f" ] || die "$f is missing from $(pwd)"; done
mkdir -p runs
command -v nvidia-smi >/dev/null || die "no GPU in this pod"
command -v sglang >/dev/null || die "sglang not found: was the pod started from lmsysorg/sglang:dev-clef?"
python3 -c 'import requests' || die "pip install requests"
curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null && die "something already listens on port $PORT: pkill -f 'sglang serve'"
nvidia-smi | tee runs/nvidia-smi_pilot.txt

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
  say "Starting $model (first start downloads about 19 GB)"
  setsid nohup sglang serve --model-path "$model" --host 127.0.0.1 --port $PORT "${CTX[@]}" > "runs/server_$name.log" 2>&1 &
  SERVER_PID=$!
  until curl -sf -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    kill -0 "$SERVER_PID" 2>/dev/null || { tail -40 "runs/server_$name.log"; die "$name server exited (see runs/server_$name.log). Out of memory? Try --context-length 4096"; }
    [ $(( $(date +%s) - start )) -le 2700 ] || die "$name not ready after 45 minutes"
    echo "  waiting... $(( $(date +%s) - start ))s"; sleep 20
  done
}

run() {  # run <judge> <model> <out>
  python3 runner.py --judge "$1" --model "$2" --pairs "${FILES[@]}" \
    --tests "$TESTS" --sample "$SAMPLE" --workers "$WORKERS" --out "runs/$3.jsonl" --base "http://127.0.0.1:$PORT"
}

serve clef Cloudflare/clef-flash
say "Clef-flash: ${#FILES[@]} files, sample=$SAMPLE (0 = all), tests $TESTS x 2 orders"
run clef Cloudflare/clef-flash "${TAG}_clef_flash"
stop_server
serve qwen Qwen/Qwen3.5-9B
say "Qwen3.5-9B: same pairs"
run qwen Qwen/Qwen3.5-9B "${TAG}_qwen35_9b"
say "Done. Copy runs/ back to the Mac, then TERMINATE the pod."
wc -l runs/"${TAG}"_*.jsonl
