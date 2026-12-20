# Is a Decision Model a Less Biased Judge Than Its Backbone?

Code and judgment logs for the paper by Mohammed Samiuddin, Maaz Malik, Mohammed Abdul Wahab and Tasneem Bano Rehman.

## Reproduce the numbers from the logs (no GPU)

Python 3, standard library only. Run from the repository root.

```bash
gunzip -k study/runs*/*.jsonl.gz
```

Main results, 9B pair and 27B pair:

```bash
python3 study/score.py study/runs/pilot_clef_flash.jsonl study/runs/pilot_qwen35_9b.jsonl
python3 study/score.py study/runs_big/big_clef.jsonl study/runs_big/big_qwen38_27b.jsonl
```

Backbone reasoning first:

```bash
python3 study/score.py study/runs_cot_full/cot_qwen35_9b.jsonl study/runs/pilot_qwen35_9b.jsonl
python3 study/score.py study/runs_cot_full/cot_qwen35_9b.jsonl study/runs/pilot_clef_flash.jsonl
```

Bandwagon follow-up (main and follow-up logs joined per judge):

```bash
cat study/runs/pilot_clef_flash.jsonl study/runs_followup/followup_clef_flash.jsonl > clef_all.jsonl
cat study/runs/pilot_qwen35_9b.jsonl study/runs_followup/followup_qwen35_9b.jsonl > qwen_all.jsonl
python3 study/score.py clef_all.jsonl qwen_all.jsonl
```

Read-out check (gaps on calls where the backbone clearly led with a letter):

```bash
python3 study/recheck_readout.py
```

Bandwagon line pointed at the right answer, backbone reasoning first (reads the `.gz` logs directly; needs `numpy`):

```bash
python3 study/score_bwright.py
```

Qwen3.8-27B reasoning first, against Clef and the one-letter backbone on the same sampled pairs (reads the `.gz` logs
directly; needs the pair files below, as it takes the first 300 pairs of each dataset in SHA-1 order):

```bash
python3 study/score_cot27.py
```

MT-Bench items that repeat a comparison, or have no clear majority once votes from both orders are pooled, are
listed in `study/mtbench_excluded.txt` and left out of scoring. The logs still contain them.

The `.md` files next to the logs are the scorer's saved output. The RM-Bench style-gap rows need the pair files below.

## Rebuild the benchmark pairs

The datasets are not redistributed here. `fetch_data.py` downloads pinned versions from their authors.

```bash
pip install -r requirements.txt
python3 study/fetch_data.py
for d in judgebench llmbar mtbench rmbench rewardbench2; do python3 study/loaders.py $d --out study/data/$d.jsonl; done
```

## Run the judges again (GPU)

Start a pod from the image `lmsysorg/sglang:dev-clef`, copy `study/` to it, then:

| Script | Runs | GPU used |
|---|---|---|
| `pilot_day.sh --full` | Clef-flash and Qwen3.5-9B | NVIDIA A40 48 GB |
| `pilot_day.sh --full --tag followup --tests bw_answer,bw_right,bw50,bw70,bw99` | Bandwagon follow-up | NVIDIA A40 48 GB |
| `big_day.sh --sample 0 --min-mass 0` | Clef and Qwen3.8-27B | NVIDIA H100 NVL 94 GB |
| `cot_day.sh --full` | Qwen3.5-9B reasoning first | NVIDIA H100 NVL 94 GB |
| `cot27_day.sh --sample 300 --tests clean,bandwagon,irrelevant` | Qwen3.8-27B reasoning first, 300 pairs per dataset | NVIDIA H100 NVL 94 GB |
| `cot27_extra.sh --to 6` | Its names and right-line tests, the right-line test for Clef and Qwen3.8-27B (one letter), and the repeat runs | NVIDIA H100 NVL 94 GB |

For long runs, `pull_cot27.sh IP PORT` on your own machine copies the reasoning log off the pod every 10 seconds,
appending only new lines, so nothing is lost if the pod stops. Logs of the 27B reasoning run are in
`study/runs_cot27/`. `cot_qwen38_27b.jsonl.gz` is the sample the paper's main 27B reasoning numbers come from;
`cot_qwen38_27b_more.jsonl.gz` holds the 803 calls of step 7 (`cot27_extra.sh --from 7`), which was stopped when the pod
was shut down. Its pairs past the sample give the out-of-sample check at the end of `cot27_score.md`.

The reasoning backbone's right-line run (`study/runs_openrouter/`) was served through OpenRouter instead, on one
provider (PrimeIntellect, bf16) with thinking off. It needs an OpenRouter key in `OPENROUTER_API_KEY` and the pair files:

```bash
python3 study/openrouter_run.py --check
python3 study/openrouter_run.py --tests bw_right
```

## Datasets

[JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench),
[RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2),
[MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments),
[RM-Bench](https://github.com/THU-KEG/RM-Bench),
[LLMBar](https://github.com/princeton-nlp/LLMBar). Each keeps its own licence.
The logs contain model outputs, which can quote parts of benchmark items.

## Licence

The code is released under the MIT licence (see `LICENSE`). The judgment logs and pair files are not covered by it:
they contain benchmark text and model outputs, and keep the licences of the datasets above and of the models that produced them.
