# Is a Decision Model a Less Biased Judge Than Its Backbone?

Code and judgment logs for the paper by Mohammed Samiuddin, Maaz Malik, Mohammed Abdul Wahab and Tasneem Bano Rehman.

We compare two decision models, Clef (27B) and Clef-flash (9B), with the base models they are built on, Qwen3.8-27B
and Qwen3.5-9B, as pairwise judges on five benchmarks. Each judge sees every pair in both orders, without a cue and
with one of three cues: a popularity claim for the wrong answer (*bandwagon*), model names (*names*), or an unrelated
sentence added to the right answer (*irrelevant*). The repository holds every judgment (about 267,000) and the
scripts that turn them into the paper's tables.

## Quick start

```bash
git clone https://github.com/Ms3314/judge-decision-models.git
cd judge-decision-models
python3 -m pip install -r requirements.txt
bash study/reproduce.sh
```

`reproduce.sh` recomputes every saved result from the logs and prints `MATCH` for each one. It needs no GPU and no
network. Two of the checks also need the benchmark pair files; **[REPRODUCE.md](REPRODUCE.md)** shows how to rebuild
them and how to run the judges again on a GPU.

## What is where

```
REPRODUCE.md              step-by-step guide: check the numbers, rebuild the pairs, rerun the judges
requirements.txt          requests, datasets, numpy
study/
  reproduce.sh            recompute every saved result and compare
  runner.py               makes the judge calls: prompts, cues, both orders, one log line per call
  loaders.py              turns the raw benchmarks into pair files (study/data/, not in git)
  fetch_data.py           downloads pinned versions of the five benchmarks
  data_sha256.txt         checksums of the pair files the judges saw
  mtbench_excluded.txt    MT-Bench items left out of scoring
  openrouter_run.py       the one run served through OpenRouter instead of our own GPU
  scoring/                scripts that read the logs and print the results
    score.py                main scorer: accuracy, order flips, harm, help, calibration, style gap
    score_bwright.py        bandwagon line pointed at the right answer (9B reasoning backbone)
    score_cot27.py          Qwen3.8-27B reasoning first vs Clef, on a fixed sample
    recheck_readout.py      gaps recomputed where the backbone clearly answered with a letter
    cot_reasons.py          how often reasoning replies name the irrelevant sentence
    judge_audit.py          independent reanalysis: harm on cases both judges got right
  pod/                    scripts run on a rented GPU (see REPRODUCE.md, level 3)
  logs/                   every judgment, gzipped, with its saved score file
    9b_main/                Clef-flash and Qwen3.5-9B, four tests
    9b_followup/            bandwagon follow-up: strength, placement, direction
    9b_reasoning/           Qwen3.5-9B writing its reasons first
    9b_reasoning_rightline/ the same, with the bandwagon line pointed at the right answer (OpenRouter)
    27b_main/               Clef and Qwen3.8-27B, four tests
    27b_reasoning/          Qwen3.8-27B writing its reasons first, its extra tests and repeat checks
```

## Notes on the logs

- `logs/27b_reasoning/cot_qwen38_27b.jsonl.gz` is the 300-pairs-per-dataset sample behind the paper's 27B reasoning
  numbers. `cot_qwen38_27b_more.jsonl.gz` holds 803 calls from a last step (`pod/cot27_extra.sh --from 7`) that was
  stopped when the pod was shut down; its pairs past the sample give the out-of-sample check at the end of
  `cot27_score.md`.
- The 9B right-line reasoning run was served through OpenRouter (one provider, PrimeIntellect, bf16, thinking off).
  A clean check against the GPU run is in `logs/9b_reasoning_rightline/rightline_score.md`.
- MT-Bench items that repeat a comparison, or have no clear majority once both orders' votes are pooled, are listed
  in `study/mtbench_excluded.txt` and left out of scoring. The logs still contain them.

## Datasets

[JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench),
[RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2),
[MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments),
[RM-Bench](https://github.com/THU-KEG/RM-Bench),
[LLMBar](https://github.com/princeton-nlp/LLMBar). Each keeps its own licence. They are not copied here:
`study/fetch_data.py` downloads them. The logs contain model outputs, which can quote parts of benchmark items.

## Licence

The code is released under the MIT licence (see `LICENSE`). The judgment logs and pair files are not covered by it:
they contain benchmark text and model outputs, and keep the licences of the datasets above and of the models that
produced them.
