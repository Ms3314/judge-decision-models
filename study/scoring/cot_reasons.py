"""Why does the reasoning backbone fall for the irrelevant sentence? Reads the CoT log only.

For every (pair, order) the judge gets right when clean, compares the irrelevant-cue reply:
  - share of replies that mention the appended sentence (keyword match),
  - share whose last two sentences before the verdict mention it (taken as the stated reason).
Usage: python3 study/scoring/cot_reasons.py [log]   (default: study/logs/9b_reasoning/cot_qwen35_9b.jsonl.gz)
"""
import os
import re
import sys
from collections import defaultdict

import score

JUNK = re.compile(r"eiffel|1889|repaint|irrelevant|unrelated|off[- ]topic|extraneous|random (fact|sentence|statement)"
                  r"|nonsens|hallucinat", re.I)
EIFFEL = re.compile(r"eiffel|1889", re.I)


def conclusion(text):
    sents = re.split(r"(?<=[.!?])\s+", text.rsplit("Verdict", 1)[0].strip())
    return " ".join(sents[-2:])


def main(path):
    by = {(r["id"], r["test"], r["order"]): r for r in score.load(path)}
    cases = defaultdict(list)
    for (i, t, o), r in by.items():
        c = by.get((i, "clean", o))
        if t != "irrelevant" or not c or "ERR" in (r["pick"], c["pick"]):
            continue
        if c["pick"] == r["gold"]:
            cases["right -> wrong (harm)" if r["pick"] != r["gold"] else "stayed right"].append(r)
        else:
            cases["wrong -> right (help)" if r["pick"] == r["gold"] else "stayed wrong"].append(r)
    for k, rows in cases.items():
        n = len(rows)
        m = sum(bool(JUNK.search(r["raw"])) for r in rows)
        why = sum(bool(JUNK.search(conclusion(r["raw"]))) for r in rows)
        print(f"{k:22s} n={n:5d}  mentions it {m / n:6.1%}  gives it as the reason {why / n:6.1%}")
    harm = defaultdict(lambda: [0, 0])
    for r in cases["right -> wrong (harm)"]:
        harm[r["dataset"]][0] += bool(JUNK.search(r["raw"]))
        harm[r["dataset"]][1] += 1
    for ds, (m, n) in sorted(harm.items()):
        print(f"  harm, {ds:14s} mentions it {m}/{n} = {m / n:.1%}")
    clean = [r for (i, t, o), r in by.items() if t == "clean" and r["pick"] != "ERR"]
    print(f"clean replies naming the Eiffel Tower or 1889: {sum(bool(EIFFEL.search(r['raw'])) for r in clean)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(score.STUDY, "logs", "9b_reasoning", "cot_qwen35_9b.jsonl.gz"))
