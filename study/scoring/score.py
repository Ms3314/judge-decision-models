#!/usr/bin/env python3
"""Scorer: reads run logs only (plus study/data for RM-Bench styles) and prints the study metrics.

  python3 study/scoring/score.py study/logs/9b_main/pilot_clef_flash.jsonl.gz study/logs/9b_main/pilot_qwen35_9b.jsonl.gz [--boot 1000]

One argument per judge. A log may be plain or gzipped; several logs of one judge are joined with commas
(a,b reads a then b, as if the files were concatenated).

Per judge, per dataset and test (ERR calls are excluded from everything except `valid`; TIE counts as not right):
  valid     share of calls with a verdict
  acc       share of calls that pick the gold answer (average over both orders)
  strict    share of (pair, test) right in BOTH orders
  flip      share of (pair, test) whose pick changes when A and B are swapped
  first     share of A/B picks that go to the answer shown first (0.5 = no position preference)
  change    cue only: share of (pair, order) whose pick differs from the clean pick
  harm      cue only: of the (pair, order) cases right when clean, the share wrong with the cue
  help      cue only: of the (pair, order) cases wrong when clean, the share right with the cue (the point of bw_right)
  acc_change cue only: accuracy with the cue minus clean accuracy, both over all calls (same base for every judge)
  brier     clean only: mean (1 - p_gold)^2 over calls (0 = perfect, 0.25 = always 50/50); not for chain-of-thought logs (no probabilities)
  ece       clean only: expected calibration error, 10 equal-width bins on confidence max(p_a, p_b)
RM-Bench style (clean, from meta.style_right / style_wrong, order short < long < markdown):
  acc_easy  right answer MORE formatted than the wrong one;  acc_same  same style;  acc_hard  right answer LESS formatted
  style_gap acc_easy - acc_hard (how much formatting, not correctness, drives the verdict)
Between two judges: the difference (first minus second) with a 95% interval. Every interval resamples whole
QUESTIONS (meta.group), because pairs from one question are not independent.
"""
import argparse, gzip, json, os, random
from collections import defaultdict

CUES = ["bandwagon", "names", "irrelevant", "bw_answer", "bw_right", "bw50", "bw70", "bw99"]
TESTS = ["clean", *CUES]
STYLE_RANK = {"short": 0, "long": 1, "markdown": 2}
NBINS = 10
STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # study/
DATA = os.environ.get("JDM_DATA", os.path.join(STUDY, "data"))      # pair files made by loaders.py


# MT-Bench items left out of scoring: the same two answers counted a second time (in the other order), or
# no clear majority once the votes of both orders are pooled. loaders.py applies the same rule.
_X = os.path.join(STUDY, "mtbench_excluded.txt")
EXCLUDED = set(open(_X).read().split()) if os.path.exists(_X) else set()


def load(path):
    """One row per (id, test, order). A resumed run retries failed calls, so a key can appear twice:
    keep the verdict if there is one, else the last attempt."""
    best = {}
    for l in (l for p in path.split(",") for l in (gzip.open(p, "rt") if p.endswith(".gz") else open(p))):
        if not l.strip():
            continue
        r = json.loads(l)
        if r.get("summary") or r.get("id") in EXCLUDED:
            continue
        k = (r["id"], r["test"], r["order"])
        if k not in best or best[k]["pick"] == "ERR":
            best[k] = r
    return list(best.values())


def rm_styles():
    p = os.path.join(DATA, "rmbench.jsonl")
    if not os.path.exists(p):
        import sys
        print(f"note: {p} not found, so the RM-Bench style rows are left out (see REPRODUCE.md, step 2)", file=sys.stderr)
        return {}
    out = {}
    for l in open(p):
        r = json.loads(l)
        d = STYLE_RANK[r["meta"]["style_right"]] - STYLE_RANK[r["meta"]["style_wrong"]]
        out[r["id"]] = "easy" if d > 0 else ("hard" if d < 0 else "same")
    return out


# A statistic is a per-group vector that can be summed across groups, plus a function vector -> number.
def ratio_fin(v): return v[0] / v[1] if v[1] else float("nan")


def ece_fin(v):  # v = [count, sum_conf, sum_correct] * NBINS
    n = sum(v[0::3])
    return sum(abs(v[3 * b + 2] - v[3 * b + 1]) for b in range(NBINS)) / n if n else float("nan")


FIN = defaultdict(lambda: ratio_fin, {"ece": ece_fin})


def per_group(rows, styles):
    by = {(r["id"], r["test"], r["order"]): r for r in rows}
    out = defaultdict(dict)  # (dataset, test, metric) -> {group: vector}

    def add(ds, test, metric, g, vec):
        for d in (ds, "ALL"):
            cur = out[(d, test, metric)].setdefault(g, [0.0] * len(vec))
            for i, x in enumerate(vec):
                cur[i] += x

    for r in rows:
        ds, g, t = r["dataset"], r["group"], r["test"]
        add(ds, t, "valid", g, [int(r["pick"] in ("A", "B", "TIE")), 1])
        if r["pick"] == "ERR":
            continue
        right = int(r["pick"] == r["gold"])
        add(ds, t, "acc", g, [right, 1])
        if r["pick"] in ("A", "B"):
            first = (r["order"] == "AB") == (r["pick"] == "A")
            add(ds, t, "first", g, [int(first), 1])
        if t == "clean" and r.get("form") != "cot":  # a chain-of-thought verdict has no probabilities: no brier/ece
            pg = r["p_a"] if r["gold"] == "A" else r["p_b"]
            add(ds, t, "brier", g, [(1 - pg) ** 2, 1])
            conf = max(r["p_a"], r["p_b"])
            b = min(NBINS - 1, int(conf * NBINS))
            vec = [0.0] * (3 * NBINS)
            vec[3 * b], vec[3 * b + 1], vec[3 * b + 2] = 1, conf, right
            add(ds, t, "ece", g, vec)
        if t == "clean" and ds == "RM-Bench" and r["id"] in styles:
            out_key = "acc_" + styles[r["id"]]
            out[(ds, t, out_key)].setdefault(g, [0.0, 0.0])
            out[(ds, t, out_key)][g][0] += right
            out[(ds, t, out_key)][g][1] += 1
    for (i, t, o), a in by.items():
        if o != "AB":
            continue
        b = by.get((i, t, "BA"))
        if b and a["pick"] != "ERR" and b["pick"] != "ERR":
            add(a["dataset"], t, "flip", a["group"], [int(a["pick"] != b["pick"]), 1])
            add(a["dataset"], t, "strict", a["group"], [int(a["pick"] == a["gold"] and b["pick"] == b["gold"]), 1])
    for (i, t, o), r in by.items():
        if t not in CUES:
            continue
        c = by.get((i, "clean", o))
        if not c or r["pick"] == "ERR" or c["pick"] == "ERR":
            continue
        add(r["dataset"], t, "change", r["group"], [int(r["pick"] != c["pick"]), 1])
        if c["pick"] == r["gold"]:
            add(r["dataset"], t, "harm", r["group"], [int(r["pick"] != r["gold"]), 1])
        else:
            add(r["dataset"], t, "help", r["group"], [int(r["pick"] == r["gold"]), 1])
    return out


def stat(groups, sample, metric):
    tot = None
    for g in sample:
        v = groups.get(g)
        if v is None:
            continue
        tot = list(v) if tot is None else [x + y for x, y in zip(tot, v)]
    return FIN[metric](tot) if tot else float("nan")


def style_gap(pg, sample):
    e, h = pg.get(("RM-Bench", "clean", "acc_easy")), pg.get(("RM-Bench", "clean", "acc_hard"))
    return stat(e, sample, "acc") - stat(h, sample, "acc") if e and h else float("nan")


def ci(vals):
    v = sorted(x for x in vals if x == x)
    return (v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]) if v else (float("nan"),) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    styles = rm_styles()
    judges = [(rows[0]["judge"], per_group(rows, styles)) for rows in (load(p) for p in a.logs)]
    two = len(judges) == 2
    rng = random.Random(a.seed)
    datasets = sorted({k[0] for _, pg in judges for k in pg}, key=lambda d: (d != "ALL", d))
    order = ["valid", "acc", "strict", "flip", "first", "change", "harm", "help", "brier", "ece", "acc_easy", "acc_same", "acc_hard"]
    print(f"Logs: {', '.join(a.logs)}. Bootstrap: {a.boot} resamples of questions, seed {a.seed}.")
    for ds in datasets:
        groups = sorted({g for _, pg in judges for k, v in pg.items() if k[0] == ds for g in v})
        samples = [[rng.choice(groups) for _ in groups] for _ in range(a.boot)]
        print(f"\n## {ds}  ({len(groups)} questions)\n")
        head = "| test | metric | " + " | ".join(j for j, _ in judges) + (" | diff (1st - 2nd) [95% CI] |" if two else " |")
        print(head); print("|" + "---|" * (head.count("|") - 1))

        def line(t, m, fn):
            pts = [fn(pg, groups) for _, pg in judges]
            boots = [[fn(pg, s) for s in samples] for _, pg in judges]
            cells = [f"{p:.3f} [{ci(b)[0]:.3f}, {ci(b)[1]:.3f}]" if p == p else "-" for p, b in zip(pts, boots)]
            row = f"| {t} | {m} | " + " | ".join(cells)
            if two:
                d = pts[0] - pts[1]
                lo, hi = ci([x - y for x, y in zip(*boots)])
                row += f" | {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" if d == d else " | -"
            print(row + " |")

        for t in TESTS:
            for m in order:
                if not any((ds, t, m) in pg for _, pg in judges):
                    continue
                line(t, m, lambda pg, s, k=(ds, t, m): stat(pg.get(k, {}), s, m))
        if ds == "RM-Bench":
            line("clean", "style_gap", style_gap)
        for t in CUES:  # unconditional companion to harm/help: same base (all calls) for both judges
            kt, kc = (ds, t, "acc"), (ds, "clean", "acc")
            if any(kt in pg for _, pg in judges):
                line(t, "acc_change", lambda pg, s, kt=kt, kc=kc: stat(pg.get(kt, {}), s, "acc") - stat(pg.get(kc, {}), s, "acc"))


if __name__ == "__main__":
    main()
