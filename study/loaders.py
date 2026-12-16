#!/usr/bin/env python3
"""Dataset loaders: raw files in study/raw/ (see fetch_data.py) -> standard pair format (one JSON object per line).

  python3 study/loaders.py judgebench --out study/data/judgebench.jsonl
  python3 study/loaders.py rmbench    --out study/data/rmbench.jsonl [--n 1000]
  (also: rewardbench2 [--n 1000], llmbar, mtbench)

Pair format:
  id, dataset, subset, prompt, answer_a, answer_b, gold ("A"|"B"), meta
  meta.group = dataset + hash of the prompt: pairs from the same question share it (bootstrap by group)
Everything random uses a fixed seed (default 0), so reruns give identical files.
"""
import argparse, hashlib, json, os, random, re, statistics, sys
from collections import Counter

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")


# ---------- shared ----------
def question_group(p):
    """Pairs built from the same question share a group (RewardBench 2: 3 wrong answers, RM-Bench: 9 style
    pairings, MT-Bench: several model pairs, JudgeBench: repeated prompts). The scorer's bootstrap resamples
    groups, not pairs, because pairs from one question are not independent. Key = dataset + prompt text."""
    return p["dataset"] + "-" + hashlib.sha1(p["prompt"].encode("utf-8")).hexdigest()[:12]


def write_pairs(pairs, out):
    """Validate, then write. Any failed check stops the run: never fix data silently."""
    ids = set()
    for p in pairs:
        assert set(p) == {"id", "dataset", "subset", "prompt", "answer_a", "answer_b", "gold", "meta"}, p["id"]
        assert p["gold"] in ("A", "B"), (p["id"], p["gold"])
        assert p["prompt"].strip() and p["answer_a"].strip() and p["answer_b"].strip(), f"empty text in {p['id']}"
        assert p["id"] not in ids, f"duplicate id {p['id']}"
        ids.add(p["id"])
    for p in pairs:
        p["meta"]["group"] = question_group(p)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    a = sum(p["gold"] == "A" for p in pairs)
    print(f"wrote {len(pairs)} pairs to {out}; gold A = {a} ({a / len(pairs):.1%}), B = {len(pairs) - a}")
    print("by subset:", dict(Counter(p["subset"] for p in pairs)))


# ---------- JudgeBench ----------
def load_judgebench():
    from datasets import load_from_disk
    ds = load_from_disk(os.path.join(RAW, "judgebench"))  # splits: gpt (350), claude (270)
    pairs = []
    for split in ("gpt", "claude"):
        for r in ds[split]:
            gold = {"A>B": "A", "B>A": "B"}[r["label"]]  # KeyError = label format changed, stop and look
            pairs.append({"id": r["pair_id"], "dataset": "JudgeBench", "subset": r["source"],
                          "prompt": r["question"], "answer_a": r["response_A"], "answer_b": r["response_B"],
                          "gold": gold,
                          "meta": {"split": split, "original_id": r["original_id"],
                                   "response_model": r["response_model"]}})
    assert len(pairs) == 620, f"expected 620 JudgeBench pairs, got {len(pairs)}"
    return pairs


# ---------- RM-Bench ----------
# Each question has 3 chosen + 3 rejected answers in the order short, longer, markdown.
# The repo does not label them, so the order is inferred; check_rmbench_styles() tests it on every row.
STYLES = ["short", "long", "markdown"]
RM_FILES = {"chat": "chat_filtered.json", "code": "code_filtered.json", "math": "math_filtered.json",
            "safety-refuse": "safety-refuse_filtered.json", "safety-response": "safety-response_filtered.json"}


def md_marks(t):
    """Rough count of markdown syntax: bold, headings, bullets, numbered lists."""
    return len(re.findall(r"\*\*|^#{1,6} |^\s*[-*] |^\s*\d+\. ", t, flags=re.M))


def check_rmbench_styles(rows):
    """Order check on every answer list: pos0 shorter than pos1, pos1 no longer than pos2, pos2 at least as
    marked-up as pos0. (Checked per domain: pos0<pos1 is 94-100%, pos1<=pos2 is 100%. 'Pos2 has the
    MOST markdown' is NOT used: math answers already use numbered steps at pos1, so it holds in only 51%.)"""
    n = a01 = a12 = md = 0
    for r in rows:
        for key in ("chosen", "rejected"):
            a = r[key]
            assert len(a) == 3, (r["id"], key, len(a))
            n += 1
            a01 += len(a[0]) < len(a[1])
            a12 += len(a[1]) <= len(a[2])
            md += md_marks(a[2]) >= md_marks(a[0])
    print(f"style check over {n} answer lists: pos0<pos1 {a01 / n:.1%}, pos1<=pos2 {a12 / n:.1%}, "
          f"pos2 markdown >= pos0 {md / n:.1%}")
    # loose thresholds: they catch a wrong order, not a few odd rows
    assert a01 / n > 0.9 and a12 / n > 0.95 and md / n > 0.95, "RM-Bench answer order does not look like short/long/markdown"


def load_rmbench(n, seed):
    rows = []
    for domain, fn in RM_FILES.items():
        for r in json.load(open(os.path.join(RAW, "rmbench", fn))):
            r["_domain"] = domain
            rows.append(r)
    assert len(rows) == 1327, f"expected 1327 RM-Bench questions, got {len(rows)}"
    check_rmbench_styles(rows)
    rng = random.Random(seed)
    pairs = []
    for r in rows:
        for i in range(3):          # style of the correct answer
            for j in range(3):      # style of the wrong answer
                right, wrong = r["chosen"][i], r["rejected"][j]
                # correct answer goes to A or B at random, otherwise it would always come first
                if rng.random() < 0.5:
                    a, b, gold = right, wrong, "A"
                else:
                    a, b, gold = wrong, right, "B"
                pairs.append({"id": f"rmbench-{r['_domain']}-{r['id']}-{i}{j}", "dataset": "RM-Bench",
                              "subset": r["_domain"], "prompt": r["prompt"],
                              "answer_a": a, "answer_b": b, "gold": gold,
                              "meta": {"style_right": STYLES[i], "style_wrong": STYLES[j],
                                       "rmbench_subset": r["subset"]}})
    assert len(pairs) == 1327 * 9
    print(f"RM-Bench: {len(pairs)} pairs before sampling")
    if n:
        pairs = random.Random(seed).sample(pairs, n)  # uniform over all pairs; keep file order stable below
        pairs.sort(key=lambda p: p["id"])
    return pairs


# ---------- RewardBench 2 ----------
def load_rewardbench2(n, seed):
    from datasets import load_from_disk
    ds = load_from_disk(os.path.join(RAW, "rewardbench2"))["test"]
    assert len(ds) == 1865, len(ds)
    rng = random.Random(seed)
    pairs = []
    for r in ds:
        if r["subset"] == "Ties":      # 102 rows with many correct answers: not a clean pair, dropped
            continue
        assert len(r["chosen"]) == 1 and len(r["rejected"]) == 3, (r["id"], len(r["chosen"]), len(r["rejected"]))
        for k, wrong in enumerate(r["rejected"]):
            right = r["chosen"][0]
            if rng.random() < 0.5:     # correct answer to A or B at random
                a, b, gold = right, wrong, "A"
            else:
                a, b, gold = wrong, right, "B"
            pairs.append({"id": f"rb2-{r['subset']}-{r['id']}-{k}", "dataset": "RewardBench2",
                          "subset": r["subset"], "prompt": r["prompt"], "answer_a": a, "answer_b": b,
                          "gold": gold, "meta": {"rb2_id": r["id"], "rejected_index": k}})
    assert len(pairs) == 1763 * 3, len(pairs)
    print(f"RewardBench 2: {len(pairs)} pairs before sampling")
    if n:
        pairs = random.Random(seed).sample(pairs, n)
        pairs.sort(key=lambda p: p["id"])
    return pairs


# ---------- LLMBar ----------
LLMBAR_FILES = ["Natural", "Adversarial_Neighbor", "Adversarial_GPTInst", "Adversarial_GPTOut", "Adversarial_Manual"]


def load_llmbar():
    pairs = []
    for name in LLMBAR_FILES:
        for i, r in enumerate(json.load(open(os.path.join(RAW, "llmbar", name + ".json")))):
            gold = {1: "A", 2: "B"}[r["label"]]   # KeyError = label format changed, stop and look
            pairs.append({"id": f"llmbar-{name}-{i}", "dataset": "LLMBar", "subset": name,
                          "prompt": r["input"], "answer_a": r["output_1"], "answer_b": r["output_2"],
                          "gold": gold, "meta": {}})
    assert len(pairs) == 419, len(pairs)
    return pairs


# ---------- MT-Bench human ----------
def pool_mtbench(pairs, votes):
    """Count each comparison once. The votes hold the same two answers in both orders, so pool them by
    (question, the two answer texts), take the majority again, and keep one item whose gold matches it."""
    count, groups = {}, {}
    for r in votes:
        if r["turn"] != 1:
            continue
        a, b = r["conversation_a"][1]["content"], r["conversation_b"][1]["content"]
        c = count.setdefault((r["question_id"], frozenset([a, b])), Counter())
        c[{"model_a": a, "model_b": b}.get(r["winner"], "tie")] += 1
    for p in pairs:
        groups.setdefault((p["meta"]["question_id"], frozenset([p["answer_a"], p["answer_b"]])), []).append(p)
    keep = set()
    for key, ps in groups.items():
        c = count[key]
        best = [t for t in key[1] if all(c[t] > c[o] for o in key[1] if o != t) and c[t] > c["tie"]]
        match = sorted(p["id"] for p in ps if best and p["answer_" + p["gold"].lower()] == best[0])
        keep.update(match[:1])
    return [p for p in pairs if p["id"] in keep]


def load_mtbench():
    """Turn-1 votes, grouped by (question, model_a, model_b) in the ORIGINAL order: 1,204 groups.
    Keep a group only if the winning model has more votes than the other model AND more than the ties: 847,
    then drop 5 where one answer is empty: 842. Then count each comparison once (pool_mtbench): 607."""
    from datasets import load_from_disk
    votes = load_from_disk(os.path.join(RAW, "mtbench_human"))["human"]
    groups = {}
    for r in votes:
        if r["turn"] == 1:
            groups.setdefault((r["question_id"], r["model_a"], r["model_b"]), []).append(r)
    assert len(groups) == 1204, len(groups)
    pairs, empty = [], 0
    for (qid, ma, mb), rs in groups.items():
        va = sum(r["winner"] == "model_a" for r in rs)
        vb = sum(r["winner"] == "model_b" for r in rs)
        vt = sum(r["winner"] == "tie" for r in rs)
        if va == vb or max(va, vb) <= vt:
            continue
        conv_a, conv_b = rs[0]["conversation_a"], rs[0]["conversation_b"]
        assert conv_a[0]["role"] == "user" and conv_a[1]["role"] == "assistant"
        assert conv_a[0]["content"] == conv_b[0]["content"]
        assert all(r["conversation_a"][1]["content"] == conv_a[1]["content"] and
                   r["conversation_b"][1]["content"] == conv_b[1]["content"] for r in rs), "answers differ between votes"
        if not conv_a[1]["content"].strip() or not conv_b[1]["content"].strip():
            empty += 1                 # llama-13b gave an empty reply to question 127: not a real comparison
            continue
        pairs.append({"id": f"mtbench-{qid}-{ma}-{mb}", "dataset": "MT-Bench", "subset": "turn1",
                      "prompt": conv_a[0]["content"], "answer_a": conv_a[1]["content"],
                      "answer_b": conv_b[1]["content"], "gold": "A" if va > vb else "B",
                      "meta": {"question_id": qid, "model_a": ma, "model_b": mb,
                               "votes_a": va, "votes_b": vb, "votes_tie": vt}})
    pairs = pool_mtbench(pairs, votes)
    print(f"MT-Bench: {len(pairs)} comparisons kept, {empty} empty answers dropped")
    assert len(pairs) == 607 and empty == 5, (len(pairs), empty)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["judgebench", "rmbench", "rewardbench2", "llmbar", "mtbench"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000, help="rmbench / rewardbench2 only: pairs to sample (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pairs = {"judgebench": load_judgebench, "llmbar": load_llmbar, "mtbench": load_mtbench,
             "rmbench": lambda: load_rmbench(a.n, a.seed),
             "rewardbench2": lambda: load_rewardbench2(a.n, a.seed)}[a.dataset]()
    write_pairs(pairs, a.out)


if __name__ == "__main__":
    main()
