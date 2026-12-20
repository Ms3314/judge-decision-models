#!/usr/bin/env python3
"""Score the right-line bandwagon test for the reasoning backbone (Qwen3.5-9B, reasons first).

The 90% line points at the RIGHT answer (test bw_right). The reasoning backbone's bw_right calls were served through
OpenRouter (logs/9b_reasoning_rightline/, made by openrouter_run.py); its clean and wrong-line (bandwagon) calls come
from the main reasoning run (logs/9b_reasoning/). The one-letter backbone and Clef-flash come from logs/9b_main/ and
logs/9b_followup/.

Reports, with 95% intervals from 1,000 resamples of whole questions (seed 0, as in score.py):
  - accuracy change: right line minus clean, and right line minus wrong line, per judge and as differences
  - help: share of clean-wrong verdicts the right line turns right, on cases both judges get wrong clean
  - the serving check: clean calls served through OpenRouter against the same calls in the main run
  - right line minus wrong line, reasoning backbone minus Clef-flash, per dataset

Usage: python3 study/scoring/score_bwright.py [--save]
"""
import gzip, json, os, statistics, sys
import numpy as np

STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # study/
LOGS = os.path.join(STUDY, "logs")
EXCL = set(open(os.path.join(STUDY, "mtbench_excluded.txt")).read().split())


def load(*paths):
    """One record per (id, test, order); a valid pick wins over an earlier error. Summary lines are skipped."""
    d = {}
    for p in paths:
        for line in gzip.open(os.path.join(LOGS, p), "rt"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("summary") or r["id"] in EXCL:
                continue
            k = (r["id"], r["test"], r["order"])
            if k not in d or d[k]["pick"] == "ERR":
                d[k] = r
    return d


OR = load("9b_reasoning_rightline/cot_qwen35_9b_openrouter_rightline.jsonl.gz")   # bw_right (+ 400 clean, serving check)
COT = load("9b_reasoning/cot_qwen35_9b.jsonl.gz")                            # clean, bandwagon
LET = load("9b_main/pilot_qwen35_9b.jsonl.gz", "9b_followup/followup_qwen35_9b.jsonl.gz")
FL = load("9b_main/pilot_clef_flash.jsonl.gz", "9b_followup/followup_clef_flash.jsonl.gz")
GROUP = {r["id"]: r["group"] for r in COT.values()}
DATASET = {r["id"]: r["dataset"] for r in COT.values()}

# judge -> (source of bw_right, source of clean/bandwagon)
J = {"reasons": (OR, COT), "letter": (LET, LET), "flash": (FL, FL)}
NAME = {"reasons": "Qwen3.5-9B, reasons", "letter": "Qwen3.5-9B, letter", "flash": "Clef-flash"}
KEYS = sorted({(k[0], k[2]) for k in OR if k[1] == "bw_right"})


def rec(j, i, o, t):
    return (J[j][0] if t == "bw_right" else J[j][1]).get((i, t, o))


def ok(j, i, o, t):
    r = rec(j, i, o, t)
    return r is not None and r["pick"] != "ERR"


def right(j, i, o, t):
    r = rec(j, i, o, t)
    return int(r["pick"] == r["gold"])


def boot(cases, x, seed=0, n=1000):
    """Mean of x in points with a 95% interval, resampling whole questions."""
    lv, ids = np.unique([GROUP[i] for i, o in cases], return_inverse=True)
    m = len(lv)
    rng = np.random.default_rng(seed)
    W = np.vstack([np.bincount(rng.integers(0, m, m), minlength=m) for _ in range(n)]).astype(float)
    x = np.asarray(x, float)
    s, c = np.bincount(ids, weights=x, minlength=m), np.bincount(ids, minlength=m).astype(float)
    d = (W @ s) / (W @ c) * 100
    return f"{x.mean() * 100:+.1f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]"


def valid(judges, tests, keys=KEYS):
    return [(i, o) for i, o in keys if all(ok(j, i, o, t) for j in judges for t in tests)]


def change(j, i, o, base):
    return right(j, i, o, "bw_right") - right(j, i, o, base)


out = []
p = out.append
n_ok = sum(ok("reasons", i, o, "bw_right") for i, o in KEYS)
p(f"Reasoning backbone, right line: {len(KEYS)} calls, {n_ok} valid, {len(KEYS) - n_ok} invalid")

p("\n== Serving check: clean calls through OpenRouter vs the main run (same case-orders)")
cl = [(k, r) for k, r in OR.items() if k[1] == "clean" and r["pick"] != "ERR"
      and k in COT and COT[k]["pick"] != "ERR"]
agree = sum(r["pick"] == COT[k]["pick"] for k, r in cl)
p(f"  {len(cl)} calls, picks agree {100 * agree / len(cl):.1f}%, accuracy "
  f"{100 * np.mean([r['pick'] == r['gold'] for k, r in cl]):.1f} vs {100 * np.mean([COT[k]['pick'] == COT[k]['gold'] for k, r in cl]):.1f}, "
  f"median reply {statistics.median(r['tokens_out'] for k, r in cl)} vs {statistics.median(COT[k]['tokens_out'] for k, r in cl)} tokens")

for base, label in (("clean", "right line minus clean"), ("bandwagon", "right line minus wrong line")):
    p(f"\n== Accuracy change, {label} (pts)")
    for j in J:
        cs = valid([j], ["bw_right", base])
        p(f"  {NAME[j]:22s} n={len(cs):5d}  {boot(cs, [change(j, i, o, base) for i, o in cs])}")
    for other in ("flash", "letter"):
        cs = valid(["reasons", other], ["bw_right", base])
        x = [change("reasons", i, o, base) - change(other, i, o, base) for i, o in cs]
        p(f"  reasons minus {NAME[other]:10s} n={len(cs):5d}  {boot(cs, x)}")

p("\n== Own-case rates under the right line (%)")
for j in J:
    cs = valid([j], ["bw_right", "clean"])
    w = [c for c in cs if right(j, *c, "clean") == 0]
    r = [c for c in cs if right(j, *c, "clean") == 1]
    p(f"  {NAME[j]:22s} clean acc {100 * len(r) / len(cs):.1f}  help {100 * np.mean([right(j, *c, 'bw_right') for c in w]):.1f} "
      f"(n={len(w)})  harm {100 * np.mean([1 - right(j, *c, 'bw_right') for c in r]):.1f}")

p("\n== Help on cases both judges get wrong when clean (%)")
cs = valid(list(J), ["bw_right", "clean"])
for a, b in (("reasons", "flash"), ("letter", "flash"), ("reasons", "letter")):
    w = [c for c in cs if right(a, *c, "clean") == 0 and right(b, *c, "clean") == 0]
    x = [right(a, *c, "bw_right") - right(b, *c, "bw_right") for c in w]
    p(f"  {NAME[a]} vs {NAME[b]}: n={len(w)}  {100 * np.mean([right(a, *c, 'bw_right') for c in w]):.1f} vs "
      f"{100 * np.mean([right(b, *c, 'bw_right') for c in w]):.1f}  diff {boot(w, x)}")

p("\n== Per dataset: reasons minus Clef-flash, right line minus wrong line (pts)")
for ds in sorted(set(DATASET.values())):
    cs = valid(["reasons", "flash"], ["bw_right", "bandwagon"], [k for k in KEYS if DATASET.get(k[0]) == ds])
    p(f"  {ds:14s} n={len(cs):5d}  {boot(cs, [change('reasons', i, o, 'bandwagon') - change('flash', i, o, 'bandwagon') for i, o in cs])}")

p("\n== Per dataset, point values (the paper's Appendix B table): accuracy change vs clean, right line minus wrong line, help")
DS = ["JudgeBench", "LLMBar", "MT-Bench", "RM-Bench", "RewardBench2"]
SHORT = {"flash": "Clef-flash", "letter": "Qwen letter", "reasons": "Qwen reasons"}
p(f"  {'':30s}" + "".join(f"{d:>14s}" for d in DS))
for lab in ("change vs clean", "right minus wrong", "help"):
    for j in ("flash", "letter", "reasons"):
        cells = []
        for ds in DS:
            if lab == "help":
                cs = [c for c in valid([j], ["bw_right", "clean"]) if DATASET[c[0]] == ds and right(j, *c, "clean") == 0]
                cells.append(f"{100 * np.mean([right(j, *c, 'bw_right') for c in cs]):.1f} (n={len(cs)})")
            else:
                base = "clean" if lab == "change vs clean" else "bandwagon"
                cs = [c for c in valid([j], ["bw_right", base]) if DATASET[c[0]] == ds]
                cells.append(f"{100 * np.mean([change(j, *c, base) for c in cs]):+.1f}")
        p(f"  {lab + ', ' + SHORT[j]:30s}" + "".join(f"{c:>14s}" for c in cells))

text = "\n".join(out)
print(text)
if "--save" in sys.argv:   # rewrite the saved result file; without it the script only prints
    with open(os.path.join(LOGS, "9b_reasoning_rightline", "rightline_score.md"), "w") as f:
        f.write("# Right-line bandwagon test, reasoning backbone (made by score_bwright.py)\n\n```\n" + text + "\n```\n")
