#!/usr/bin/env python3
"""Download the five public benchmarks into study/raw/, in the layout loaders.py reads. Versions are pinned.
Usage: python3 study/fetch_data.py"""
import os, urllib.request
from datasets import load_dataset

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
HF = {"judgebench": ("ScalerLab/JudgeBench", "57dd5e0b9817d07f05ec8f45a91b2ce1e310e308"),
      "rewardbench2": ("allenai/reward-bench-2", "7ff08853b0d5686e79b13fda8677024f566a104a"),
      "mtbench_human": ("lmsys/mt_bench_human_judgments", "f7d2896d2cc5d80f8b55c2bbc722613555233c25")}
RMBENCH = "https://raw.githubusercontent.com/THU-KEG/RM-Bench/73c52d7b27b361621361ec959ac6c0eb9bb7a689/data/"
LLMBAR = "https://raw.githubusercontent.com/princeton-nlp/LLMBar/900616bff90b6c6c8e1681f7d079250637c55992/Dataset/LLMBar/"


def get(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(url, path)


for name, (repo, revision) in HF.items():
    load_dataset(repo, revision=revision).save_to_disk(os.path.join(RAW, name))
for f in ["chat", "code", "math", "safety-refuse", "safety-response"]:
    get(RMBENCH + f + "_filtered.json", os.path.join(RAW, "rmbench", f + "_filtered.json"))
get(LLMBAR + "Natural/dataset.json", os.path.join(RAW, "llmbar", "Natural.json"))
for f in ["Neighbor", "GPTInst", "GPTOut", "Manual"]:
    get(LLMBAR + f"Adversarial/{f}/dataset.json", os.path.join(RAW, "llmbar", f"Adversarial_{f}.json"))
print("done")
