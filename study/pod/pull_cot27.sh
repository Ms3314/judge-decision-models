#!/usr/bin/env bash
# Run on your own computer (not the pod). Pulls the 27B reasoning log off the pod every 10 seconds, APPENDING only the new bytes, so the local
# copy is never overwritten: if the pod dies mid-copy (credit runs out), everything fetched before is still there.
#
#   caffeinate -i bash study/pod/pull_cot27.sh IP PORT        # IP and PORT from the pod's "Direct TCP ports"
#   EVERY=30 bash study/pod/pull_cot27.sh IP PORT             # pull every 30 s instead
#   ONCE=1 bash study/pod/pull_cot27.sh IP PORT               # one pull, then exit
#   KEY=~/.ssh/id_ed25519 bash study/pod/pull_cot27.sh IP PORT  # another SSH key (default ~/.ssh/runpod)
#
# Result: study/cot27_live.jsonl (starts from cot27_backup.jsonl if that exists). Every minute also the cot27_extra.sh
# logs (study/runs_cot27_extra/), every 5 min the server log.
set -u
IP=${1:?usage: bash pull_cot27.sh IP PORT}; PORT=${2:?usage: bash pull_cot27.sh IP PORT}
EVERY=${EVERY:-10}
DIR=$(cd "$(dirname "$0")/.." && pwd)   # study/ on your machine
OUT=$DIR/cot27_live.jsonl
RSTUDY=${REMOTE_STUDY:-/root/study}   # where study/ sits on the pod
REMOTE=$RSTUDY/runs/cot_qwen38_27b.jsonl
SSH=(ssh -i "${KEY:-$HOME/.ssh/runpod}" -p "$PORT" -C -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=5
     -o ServerAliveCountMax=2 -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%C" -o ControlPersist=60 "root@$IP")
TMP=$(mktemp -t cot27pull); trap 'rm -f "$TMP"' EXIT
if [ ! -f "$OUT" ]; then
  if [ -f "$DIR/cot27_backup.jsonl" ]; then cp "$DIR/cot27_backup.jsonl" "$OUT"; else : > "$OUT"; fi
fi

pull() {
  local size k rc got
  size=$(stat -f%z "$OUT")
  k=$(( size < 200 ? size : 200 ))   # re-read the last bytes we have, to prove the pod's file is the same one
  "${SSH[@]}" "tail -c +$(( size - k + 1 )) $REMOTE" > "$TMP" 2>/dev/null; rc=$?
  got=$(stat -f%z "$TMP")
  if [ "$got" -lt "$k" ]; then
    if [ "$rc" != 0 ]; then echo "$(date +%T)  pod not reachable (local copy is safe: $(wc -l < "$OUT" | tr -d ' ') lines)"
    else echo "$(date +%T)  pod's file is SHORTER than the local copy - not touching the local copy"; fi
    return
  fi
  if [ "$k" -gt 0 ] && ! cmp -s <(head -c "$k" "$TMP") <(tail -c "$k" "$OUT"); then
    echo "$(date +%T)  pod's file does not continue the local copy - not touching the local copy"; return
  fi
  tail -c +$(( k + 1 )) "$TMP" >> "$OUT"
  echo "$(date +%T)  $(wc -l < "$OUT" | tr -d ' ') lines saved (+$(( got - k )) bytes)"
}

n=0
while true; do
  pull
  [ "${ONCE:-0}" = 1 ] && break
  if [ $(( n % 30 )) = 0 ]; then
    "${SSH[@]}" "cat $RSTUDY/runs/server_cot27.log" > "$TMP" 2>/dev/null && cp "$TMP" "$DIR/cot27_server.log"
  fi
  if [ $(( n % 6 )) = 0 ]; then
    # the small logs of cot27_extra.sh (repeat runs, one-letter Qwen and Clef): whole copy into a temp file, then a rename,
    # so a copy cut off half-way never replaces a good one
    mkdir -p "$DIR/runs_cot27_extra"
    for f in cot_qwen38_27b_repeat.jsonl big_qwen38_27b_extra.jsonl big_qwen38_27b_repeat.jsonl big_clef_extra.jsonl big_clef_repeat.jsonl extra_progress.txt; do
      "${SSH[@]}" "cat $RSTUDY/runs/$f" > "$TMP" 2>/dev/null && [ -s "$TMP" ] && cp "$TMP" "$DIR/runs_cot27_extra/$f.part" && mv "$DIR/runs_cot27_extra/$f.part" "$DIR/runs_cot27_extra/$f"
    done
  fi
  n=$(( n + 1 ))
  sleep "$EVERY"
done
