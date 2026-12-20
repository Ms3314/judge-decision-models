#!/usr/bin/env bash
# Recompute every saved result file from the logs and check that nothing changed. No GPU, no network.
#
#   bash study/reproduce.sh            # all checks; the scorers run in parallel (see REPRODUCE.md for the time)
#   bash study/reproduce.sh --quick    # skip the five long score.py runs
#
# Needs Python 3.10+ with numpy. Five checks also need the pair files in study/data/ (REPRODUCE.md, level 2);
# without them those checks are reported as SKIPPED, not as failures.
# Fresh output goes to study/reproduced/ (not tracked by git); the saved files in study/logs/ are never touched.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
OUT=reproduced; mkdir -p "$OUT"
L=logs
"$PY" -c 'import sys, numpy; assert sys.version_info >= (3, 10)' 2>/dev/null || { echo "needs Python 3.10+ with numpy (pip install numpy)"; exit 2; }
HAVE_DATA=0; [ -f "${JDM_DATA:-data}/rmbench.jsonl" ] && [ -f "${JDM_DATA:-data}/judgebench.jsonl" ] && HAVE_DATA=1

# name | saved file ("-" = nothing saved, output is only written for reading) | how to compare | needs data | command
JOBS=()
add() { JOBS+=("$1|$2|$3|$4|$5"); }
if [ "$QUICK" = 0 ]; then
  add 9b_main "$L/9b_main/full_score.md" skip1 1 \
    "scoring/score.py $L/9b_main/pilot_clef_flash.jsonl.gz $L/9b_main/pilot_qwen35_9b.jsonl.gz"
  add 9b_followup "$L/9b_followup/followup_score.md" skip1 1 \
    "scoring/score.py $L/9b_main/pilot_clef_flash.jsonl.gz,$L/9b_followup/followup_clef_flash.jsonl.gz $L/9b_main/pilot_qwen35_9b.jsonl.gz,$L/9b_followup/followup_qwen35_9b.jsonl.gz"
  add 9b_reasoning_vs_letter "$L/9b_reasoning/cot_vs_plain_score.md" skip1 1 \
    "scoring/score.py $L/9b_reasoning/cot_qwen35_9b.jsonl.gz $L/9b_main/pilot_qwen35_9b.jsonl.gz"
  add 9b_reasoning_vs_clefflash "$L/9b_reasoning/cot_vs_clefflash_score.md" skip1 1 \
    "scoring/score.py $L/9b_reasoning/cot_qwen35_9b.jsonl.gz $L/9b_main/pilot_clef_flash.jsonl.gz"
  add 27b_main "$L/27b_main/big_score.md" skip1 1 \
    "scoring/score.py $L/27b_main/big_clef.jsonl.gz $L/27b_main/big_qwen38_27b.jsonl.gz"
fi
add 9b_reasoning_rightline "$L/9b_reasoning_rightline/rightline_score.md" fenced 0 "scoring/score_bwright.py"
add 27b_reasoning "$L/27b_reasoning/cot27_score.md" whole 1 "scoring/score_cot27.py"
add readout_check - none 0 "scoring/recheck_readout.py"
add reasoning_reasons - none 0 "scoring/cot_reasons.py"
add audit - none 0 "scoring/judge_audit.py --reps 1000 --seed 0"   # the paper's settings

echo "Recomputing the saved results from study/logs/ (all scorers at once; the longest takes a few minutes) ..."
start=$(date +%s)
for j in "${JOBS[@]}"; do
  IFS='|' read -r name saved how data cmd <<< "$j"
  [ "$data" = 1 ] && [ "$HAVE_DATA" = 0 ] && continue
  # shellcheck disable=SC2086
  ( "$PY" $cmd > "$OUT/$name.out" 2> "$OUT/$name.err"; echo $? > "$OUT/$name.rc" ) &
done
wait

pass=0; fail=0; skip=0
for j in "${JOBS[@]}"; do
  IFS='|' read -r name saved how data cmd <<< "$j"
  printf '%-28s' "$name"
  if [ "$data" = 1 ] && [ "$HAVE_DATA" = 0 ]; then echo "SKIPPED (needs the pair files in study/data)"; skip=$((skip + 1)); continue; fi
  if [ "$(cat "$OUT/$name.rc")" != 0 ]; then echo "ERROR (see study/$OUT/$name.err)"; fail=$((fail + 1)); continue; fi
  case "$how" in
    none)   echo "ran     study/$OUT/$name.out"; continue ;;
    skip1)  a=$(sed 1d "$OUT/$name.out"); b=$(sed 1d "$saved") ;;            # first line lists the log paths
    fenced) a=$(cat "$OUT/$name.out"); b=$(sed '1,3d;$d' "$saved") ;;        # saved file adds a heading and a code fence
    whole)  a=$(cat "$OUT/$name.out"); b=$(cat "$saved") ;;
  esac
  if [ "$a" = "$b" ]; then echo "MATCH   study/$saved"; pass=$((pass + 1))
  else echo "DIFFERS from study/$saved (compare with study/$OUT/$name.out)"; fail=$((fail + 1)); fi
done
echo
echo "$pass match, $fail differ or failed, $skip skipped, in $(( $(date +%s) - start )) s."
[ "$fail" = 0 ]
