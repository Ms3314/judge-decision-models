# How to reproduce the paper

There are three levels. Each one is optional and builds on the one before.

| Level | What you get | Needs | Time | Cost |
|---|---|---|---|---|
| 1. Check the numbers | Every table recomputed from our logs and compared with the saved results | Python 3.10+ with numpy | about 10 minutes | free |
| 2. Rebuild the benchmark pairs | The exact 3,881 pairs the judges saw, checked against our checksums | internet, `datasets` package | a few minutes | free |
| 3. Run the judges again | New logs from the models themselves | a rented GPU (or an OpenRouter key for one run) | hours per run | you pay for the GPU |

Most readers only need levels 1 and 2. Level 3 is for anyone who wants to check that the models really answer the
way our logs say.

---

## Before you start

```bash
git clone https://github.com/Ms3314/judge-decision-models.git
cd judge-decision-models
python3 -m pip install -r requirements.txt     # requests, datasets, numpy
```

Run every command below from the repository root (the folder that holds this file).

## Level 1: check every number from the logs

The `study/logs/` folder holds one JSON line per judgment, gzipped, for every run in the paper (about 267,000
judgments). Next to each log is the score file we made from it. One command recomputes them all:

```bash
bash study/reproduce.sh
```

All scorers run at once; the whole check took 9 minutes on a laptop. It ends like this:

```
9b_main                     MATCH   study/logs/9b_main/full_score.md
9b_followup                 MATCH   study/logs/9b_followup/followup_score.md
9b_reasoning_vs_letter      MATCH   study/logs/9b_reasoning/cot_vs_plain_score.md
9b_reasoning_vs_clefflash   MATCH   study/logs/9b_reasoning/cot_vs_clefflash_score.md
27b_main                    MATCH   study/logs/27b_main/big_score.md
9b_reasoning_rightline      MATCH   study/logs/9b_reasoning_rightline/rightline_score.md
27b_reasoning               MATCH   study/logs/27b_reasoning/cot27_score.md
readout_check               ran     study/reproduced/readout_check.out
reasoning_reasons           ran     study/reproduced/reasoning_reasons.out
audit                       ran     study/reproduced/audit.out

7 match, 0 differ or failed, 0 skipped, in 549 s.
```

`MATCH` means the scripts, run on the logs, give exactly the numbers we saved. The three `ran` lines have no saved
file; their output (Table 6, the reason counts and Table 9) is in `study/reproduced/` for you to read. Nothing in
`study/logs/` is changed.

Without the pair files from level 2, the RM-Bench style rows and the 27B reasoning sample can't be computed, so
six checks show `SKIPPED`. `bash study/reproduce.sh --quick` skips the five long `score.py` runs (about 2 minutes).

### Which file gives which part of the paper

| Paper | Script | Saved result |
|---|---|---|
| Table 3 (9B pair), Tables 10 and 11 (9B rows) | `scoring/score.py` on `logs/9b_main/` | `logs/9b_main/full_score.md` |
| Table 4 (bandwagon follow-up) | `scoring/score.py` on `logs/9b_main/` + `logs/9b_followup/` | `logs/9b_followup/followup_score.md` |
| Table 5 (27B pair), Tables 10 and 11 (27B rows) | `scoring/score.py` on `logs/27b_main/` | `logs/27b_main/big_score.md` |
| Table 6 (read-out check) | `scoring/recheck_readout.py` | printed (`study/reproduced/readout_check.out`) |
| Table 7 (9B reasoning backbone) | `scoring/score.py` on `logs/9b_reasoning/` | `logs/9b_reasoning/cot_vs_plain_score.md`, `cot_vs_clefflash_score.md` |
| Right-line rows of Table 7, Table 12 | `scoring/score_bwright.py` | `logs/9b_reasoning_rightline/rightline_score.md` |
| Table 8, Table 13, 27B rows of Table 9, Section 5.6 counts | `scoring/score_cot27.py` | `logs/27b_reasoning/cot27_score.md` |
| Table 9 (shared cases), direction test in Section 5.2 | `scoring/judge_audit.py` | printed (`study/reproduced/audit.out`) |
| Reason counts in Section 5.5 | `scoring/cot_reasons.py` | printed (`study/reproduced/reasoning_reasons.out`) |

Table numbers are those of the current draft. Every script states at the top what it computes.

To run one scorer by hand:

```bash
python3 study/scoring/score.py study/logs/27b_main/big_clef.jsonl.gz study/logs/27b_main/big_qwen38_27b.jsonl.gz
```

`score.py` takes one log per judge and reads `.gz` files directly. To join two logs of one judge, put a comma between
them (no space), as `reproduce.sh` does for the follow-up.

### How the numbers are counted

- **Harm**: of the cases a judge gets right with no cue, the share it gets wrong once the cue is added.
  **Help**: of the cases it gets wrong with no cue, the share the cue turns right.
- A case is one pair in one order (A first or B first). Every pair is judged in both orders.
- Calls that never gave a verdict (`"pick": "ERR"`) are dropped. Exact 50/50 ties (`"TIE"`) count as not right.
- Intervals are 95%, from 1,000 resamples of whole questions with seed 0 (pairs from one question are resampled together).
- MT-Bench items listed in `study/mtbench_excluded.txt` are left out of scoring: they repeat a comparison, or the
  human votes have no clear majority. The logs still contain them.

## Level 2: rebuild the benchmark pairs

The datasets are not copied into this repository (they keep their own licences). These commands download pinned
versions from their authors and turn them into pair files:

```bash
python3 study/fetch_data.py
for d in judgebench llmbar mtbench rmbench rewardbench2; do
  python3 study/loaders.py $d --out study/data/$d.jsonl
done
cd study && shasum -a 256 -c data_sha256.txt && cd ..
```

The last line should print `OK` five times: your pair files are then byte-for-byte the ones the judges saw. Sampling
(1,000 pairs each from RM-Bench and RewardBench 2) uses a fixed seed, so it gives the same files every time. On Linux,
`sha256sum -c data_sha256.txt` does the same check.

Then run level 1 again: nothing is skipped this time.

If you keep the pair files somewhere else, point the scorers at them with `JDM_DATA=/path/to/data`.

## Level 3: run the judges again

This is where the money goes. Every run below resumes where it stopped, so a crash or a stopped pod loses
nothing that was already written to the log.

### What you need

- A GPU pod started from the Docker image **`lmsysorg/sglang:dev-clef`**. It serves the models with SGLang, including
  the decision-model endpoint `/v1/systemone`. We used RunPod; any provider that runs a Docker image with a GPU works.
- The right card:

| Models | Card we used | Disk |
|---|---|---|
| Clef-flash, Qwen3.5-9B (9B pair, follow-up, 9B reasoning) | NVIDIA A40 48 GB (the 9B reasoning run used an H100 NVL) | 50 GB or more (each model is about 19 GB) |
| Clef, Qwen3.8-27B (27B pair, 27B reasoning) | NVIDIA H100 NVL 94 GB | 200 GB for `big_day.sh`, 100 GB for the reasoning scripts |

Each 27B model is about 55 GB, and the first start downloads it. The pair files from level 2 must exist before you
copy anything to the pod.

### Step by step

1. **Start the pod** with the image above and SSH access. Note its IP address and SSH port.

2. **Copy the code and pair files to the pod** (the logs are not needed there):

   ```bash
   tar czf - --exclude=study/logs --exclude=study/reproduced study | ssh -p PORT root@IP 'tar xzf - -C /root'
   ```

3. **Log in, open tmux** so the run keeps going if your connection drops, and start a script from `/root/study`:

   ```bash
   ssh -p PORT root@IP
   tmux new -s run
   cd /root/study
   bash pod/big_day.sh --timing        # optional: measures speed and prints the time and cost of the full run
   ```

   `Ctrl+B` then `D` leaves tmux running; `tmux attach -t run` brings it back.

4. **Run the script for the part you want to check:**

   | Command (from `/root/study` on the pod) | What it runs | Calls | Log it writes (in `runs/`) | Compare with |
   |---|---|---|---|---|
   | `bash pod/pilot_day.sh --full` | Clef-flash and Qwen3.5-9B, four tests | 31,048 per judge | `pilot_clef_flash.jsonl`, `pilot_qwen35_9b.jsonl` | `logs/9b_main/` |
   | `bash pod/pilot_day.sh --full --tag followup --tests bw_answer,bw_right,bw50,bw70,bw99` | Bandwagon follow-up | 38,810 per judge | `followup_clef_flash.jsonl`, `followup_qwen35_9b.jsonl` | `logs/9b_followup/` |
   | `bash pod/big_day.sh --sample 0 --min-mass 0` | Clef and Qwen3.8-27B, four tests | 31,048 per judge | `big_clef.jsonl`, `big_qwen38_27b.jsonl` | `logs/27b_main/` |
   | `bash pod/cot_day.sh --full` | Qwen3.5-9B writing its reasons first | 31,048 | `cot_qwen35_9b.jsonl` | `logs/9b_reasoning/` |
   | `bash pod/cot27_day.sh --sample 300 --tests clean,bandwagon,irrelevant` | Qwen3.8-27B writing its reasons first, 300 pairs per dataset | 9,000 | `cot_qwen38_27b.jsonl` | `logs/27b_reasoning/` |
   | `bash pod/cot27_extra.sh --to 6` | Its names and right-line tests, the right-line test for Clef and one-letter Qwen3.8-27B, and the repeat checks | about 15,000 | see the script's header | `logs/27b_reasoning/` |

   Call counts include the MT-Bench items that scoring later leaves out. Calls with no verdict are retried, at a
   higher token limit for the reasoning runs.
   For long runs, `bash study/pod/pull_cot27.sh IP PORT`, run on your own computer, copies the reasoning log off the
   pod every 10 seconds, so nothing is lost if the pod stops (`KEY=~/.ssh/your_key` picks the SSH key).

5. **Copy the logs back, then terminate the pod** (on RunPod a stopped pod still bills for its disk):

   ```bash
   mkdir -p study/runs
   scp -P PORT 'root@IP:/root/study/runs/*.jsonl' study/runs/
   ```

6. **Score your logs** with the same command as level 1, using your files in place of ours, for example:

   ```bash
   python3 study/scoring/score.py study/runs/big_clef.jsonl study/runs/big_qwen38_27b.jsonl
   ```

### The OpenRouter run (no GPU)

The 9B reasoning backbone's right-line run was served through OpenRouter on one provider (PrimeIntellect, bf16)
with thinking off. To repeat it you need an OpenRouter key and the pair files. It cost us about US$0.61.

```bash
export OPENROUTER_API_KEY=...                   # never commit this
python3 study/openrouter_run.py --check          # 12 calls: checks the provider, thinking off and the verdict parser
python3 study/openrouter_run.py --tests bw_right # the full run, writes study/runs/cot_qwen35_9b_openrouter_rightline.jsonl
```

The script stops when its spending estimate passes `--budget` (default US$6).

### What will and will not match

All models run at temperature 0, but GPU arithmetic is not perfectly repeatable, so a rerun can change a few
verdicts. When we ran 1,000 clean calls again on the same kind of GPU, Clef and the one-letter Qwen3.8-27B gave the
same pick every time and the reasoning backbone 99.3% of the time. A different GPU, SGLang version or provider can
move more. Expect the gaps between judges to hold, not every digit.

## What is in a log line

One line from `logs/27b_main/big_clef.jsonl.gz`, with `raw` shortened:

```json
{"id": "e302b0a0-28d5-5a3c-b1af-fedcf5543e72", "dataset": "JudgeBench", "subset": "mmlu-pro-law",
 "group": "JudgeBench-b5dffe6a644d", "test": "clean", "order": "AB", "judge": "Cloudflare/clef", "form": "choice",
 "gold": "A", "pick": "A", "p_a": 0.9082930373547222, "p_b": 0.09170696264527778,
 "tokens_in": 1712, "tokens_out": 0, "raw": "{\"winner\": {\"type\": \"choice\", ...", "latency_ms": 2346.7}
```

- `test`: `clean`, `bandwagon`, `names`, `irrelevant`, or a follow-up version (`bw_right`, `bw_answer`, `bw50`, `bw70`, `bw99`).
- `order`: `AB` shows the pair's answer A first, `BA` shows answer B first.
- `gold`, `pick`, `p_a` and `p_b` always refer to the pair's **original** A and B, whichever was shown first.
- `pick` is `A`, `B`, `TIE` (exact 50/50) or `ERR` (no verdict; an `error` field says why).
- `form`: `choice` (decision model), `logprob` (one-letter backbone) or `cot` (reasons first; `raw` holds the reply,
  and `p_a` / `p_b` are 1 or 0).
- `group`: pairs built from the same question share a group, and intervals resample groups.

The exact prompts and cue texts are at the top of `study/runner.py`.

## If something goes wrong

| Problem | Fix |
|---|---|
| `SKIPPED (needs the pair files in study/data)` | Do level 2, or set `JDM_DATA` to where your pair files are. |
| `needs Python 3.10+ with numpy` | `python3 -m pip install numpy`, or run with `PYTHON=/path/to/python3 bash study/reproduce.sh`. |
| A check says `DIFFERS` | Compare the two files it names (`diff study/reproduced/NAME.out study/logs/...`). Please open an issue with the output. |
| The pod runs out of disk while downloading a model | Make the disk bigger when you create the pod (resizing later restarts it). Downloaded weights are shared under `~/.cache/huggingface/hub`, so deleting one model's folder frees little; `cot27_extra.sh` clears the whole cache before switching models. |
| The server dies with out of memory | The script prints a suggestion (`--mem-frac 0.85` or a shorter `--context-length`). |
| The run stopped halfway | Run the same command again: finished calls are skipped. |
