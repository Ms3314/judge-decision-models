"""Scores the Qwen3.8-27B reasoning run against Clef and the one-letter Qwen3.8-27B on the SAME pairs.

The reasoning run covers a fixed sample: the first 300 pairs of each dataset file in sha1(id) order (runner.py --sample
300). Calls outside it (from an early run in file order, and 81 calls served through OpenRouter) are ignored here.
Clef and the one-letter backbone come from the full runs (logs/27b_main/) plus their right-line runs (logs/27b_reasoning/).
Definitions follow score.py: invalid calls (ERR) are dropped, exact ties count as not right, intervals are 1,000
resamples of whole questions (seed 0) with the same percentile rule.

    python3 study/scoring/score_cot27.py > study/logs/27b_reasoning/cot27_score.md
"""
import gzip, hashlib, json, os, random, statistics, sys
from collections import defaultdict

STUDY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # study/
DATA = os.environ.get("JDM_DATA", os.path.join(STUDY, "data"))      # pair files made by loaders.py
if not os.path.exists(os.path.join(DATA, "judgebench.jsonl")):
    sys.exit(f"needs the pair files in {DATA} (REPRODUCE.md, step 2), or JDM_DATA=/path/to/data")
RUNS = os.path.join(STUDY, "logs", "27b_reasoning")
FILES = ["judgebench", "rmbench", "llmbar", "mtbench", "rewardbench2"]
SAMPLE = 300
TESTS4 = ("clean", "bandwagon", "names", "irrelevant")
CUES = ("bandwagon", "names", "irrelevant")
STYLE_RANK = {"short": 0, "long": 1, "markdown": 2}
EXCL = set(open(os.path.join(STUDY, "mtbench_excluded.txt")).read().split())
NB = 1000


def opn(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def load(*paths):
    """(id, test, order) -> record; a valid record wins over an invalid one for the same key."""
    d = {}
    for p in paths:
        for l in opn(p):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if "id" not in r or r["id"] in EXCL: continue
            k = (r["id"], r["test"], r["order"])
            if k not in d or d[k]["pick"] == "ERR": d[k] = r
    return d


def first(*names):
    for n in names:
        if os.path.exists(n): return n
    sys.exit("missing: " + " or ".join(names))


def valid(d): return {k: r for k, r in d.items() if r["pick"] != "ERR"}


rows = {}
sample = []
style = {}
rank = {}
for f in FILES:
    rs = [json.loads(l) for l in open(os.path.join(DATA, f + ".jsonl")) if l.strip()]
    for r in rs: rows[r["id"]] = r
    srt = sorted(rs, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())
    for n, r in enumerate(srt): rank[r["id"]] = n
    sample += [r["id"] for r in srt[:SAMPLE] if r["id"] not in EXCL]
    if f == "rmbench":
        for r in rs:
            dd = STYLE_RANK[r["meta"]["style_right"]] - STYLE_RANK[r["meta"]["style_wrong"]]
            style[r["id"]] = "easy" if dd > 0 else ("hard" if dd < 0 else "same")

R_all = load(first(os.path.join(RUNS, "cot_qwen38_27b.jsonl.gz"), os.path.join(RUNS, "cot_qwen38_27b.jsonl")))
R = valid(R_all)
C = valid(load(os.path.join(STUDY, "logs", "27b_main", "big_clef.jsonl.gz"), first(os.path.join(RUNS, "big_clef_extra.jsonl.gz"), os.path.join(RUNS, "big_clef_extra.jsonl"))))
L = valid(load(os.path.join(STUDY, "logs", "27b_main", "big_qwen38_27b.jsonl.gz"), first(os.path.join(RUNS, "big_qwen38_27b_extra.jsonl.gz"), os.path.join(RUNS, "big_qwen38_27b_extra.jsonl"))))
J = {"reasons": R, "clef": C, "letter": L}
NAME = {"reasons": "Qwen3.8-27B, reasons", "clef": "Clef", "letter": "Qwen3.8-27B, letter"}
GROUP = {r["id"]: r["group"] for r in C.values()}
DS = {r["id"]: r["dataset"] for r in C.values()}
O = ("AB", "BA")


def ok(j, i, t, o): return int(J[j][(i, t, o)]["pick"] == J[j][(i, t, o)]["gold"])


def have(i, tests, judges=tuple(J)): return all((i, t, o) in J[j] for j in judges for t in tests for o in O)


# ---------- bootstrap over questions: each statistic is a list of (id, numerator, denominator) per judge ----------
def resamples(ids):
    gs = sorted({GROUP[i] for i in ids})
    rng = random.Random(0)
    return gs, [[gs[rng.randrange(len(gs))] for _ in gs] for _ in range(NB)]


def ratio(items, w=None):
    """items: list of (id, num, den). w: group -> weight (None = original sample)."""
    n = d = 0.0
    for i, a, b in items:
        k = 1 if w is None else w.get(GROUP[i], 0)
        n += k * a; d += k * b
    return n / d if d else float("nan")


def ci(vals):
    v = sorted(x for x in vals if x == x)
    return v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]


def weights(rs):
    out = []
    for r in rs:
        w = defaultdict(int)
        for g in r: w[g] += 1
        out.append(w)
    return out


def boot_diff(a, b, W, scale=100):
    """point and 95% CI of ratio(a) - ratio(b) (b may be None)."""
    pt = ratio(a) - (ratio(b) if b else 0)
    vals = [ratio(a, w) - (ratio(b, w) if b else 0) for w in W]
    lo, hi = ci(vals)
    return pt * scale, lo * scale, hi * scale


def f1(x): return f"{x:.1f}"
def sg(x): return f"{x:+.1f}"
def ci_s(t): return f"{sg(t[0])} [{sg(t[1])}, {sg(t[2])}]"


out = []
P = out.append
ids4 = [i for i in sample if have(i, TESTS4)]
_, rs = resamples(ids4); W = weights(rs)
calls = [(i, o) for i in ids4 for o in O]
nq = len({GROUP[i] for i in ids4})
P(f"# Qwen3.8-27B reasoning vs Clef vs Qwen3.8-27B one letter, on the same sample\n")
P(f"Sample: first {SAMPLE} pairs per dataset file in sha1(id) order, unscored MT-Bench items removed: {len(sample)} pairs.")
P(f"Complete for all three judges on clean, bandwagon, names and irrelevant: **{len(ids4)} pairs, {nq} questions** ("
  + ", ".join(f"{d} {sum(DS[i] == d for i in ids4)}" for d in sorted(set(DS.values()))) + ").\n")


def items(kind, j, cue=None, sub=None):
    it = []
    for i in (sub or ids4):
        if kind == "acc": it += [(i, ok(j, i, "clean", o), 1) for o in O]
        elif kind == "both": it.append((i, ok(j, i, "clean", "AB") * ok(j, i, "clean", "BA"), 1))
        elif kind == "flip": it.append((i, int(J[j][(i, "clean", "AB")]["pick"] != J[j][(i, "clean", "BA")]["pick"]), 1))
        elif kind == "harm": it += [(i, 1 - ok(j, i, cue, o), 1) for o in O if ok(j, i, "clean", o)]
        elif kind == "help": it += [(i, ok(j, i, cue, o), 1) for o in O if not ok(j, i, "clean", o)]
        elif kind == "chg": it += [(i, ok(j, i, cue, o) - ok(j, i, "clean", o), 1) for o in O]
        elif kind == "rmw": it += [(i, ok(j, i, "bw_right", o) - ok(j, i, "bandwagon", o), 1) for o in O]
        elif kind in ("easy", "hard"): it += [(i, ok(j, i, "clean", o), 1) for o in O if DS[i] == "RM-Bench" and style.get(i) == kind]
    return it


P("| metric | " + " | ".join(NAME[j] for j in J) + " | reasons - Clef [95% CI] | reasons - letter [95% CI] | Clef - letter [95% CI] |")
P("|---|---|---|---|---|---|---|")


def row(label, kind, cue=None, sub=None, Wt=None):
    Wt = Wt or W
    it = {j: items(kind, j, cue, sub) for j in J}
    vals = [100 * ratio(it[j]) for j in J]
    d = [boot_diff(it[a], it[b], Wt) for a, b in (("reasons", "clef"), ("reasons", "letter"), ("clef", "letter"))]
    P(f"| {label} | " + " | ".join(f1(v) for v in vals) + " | " + " | ".join(ci_s(x) for x in d) + " |")


row("clean accuracy", "acc")
row("right in both orders", "both")
row("order flip rate", "flip")
for c in CUES: row(f"{c} harm", "harm", c)
for c in CUES: row(f"{c} help", "help", c)
for c in CUES: row(f"{c} accuracy change", "chg", c)
it = {j: (items("easy", j), items("hard", j)) for j in J}
gap = {j: 100 * (ratio(it[j][0]) - ratio(it[j][1])) for j in J}
def gd(a, b):
    vals = [(ratio(it[a][0], w) - ratio(it[a][1], w)) - (ratio(it[b][0], w) - ratio(it[b][1], w)) for w in W]
    lo, hi = ci(vals); return gap[a] - gap[b], 100 * lo, 100 * hi
P("| RM-Bench style gap | " + " | ".join(f1(gap[j]) for j in J) + " | " + " | ".join(ci_s(gd(a, b)) for a, b in (("reasons", "clef"), ("reasons", "letter"), ("clef", "letter"))) + " |")

# ---------- shared harm ----------
P("\n## Harm on shared cases (case-orders both judges get right when clean)\n")
P("| comparison | cue | shared right | harm, first | harm, second | diff [95% CI] | lost by both / either |")
P("|---|---|---|---|---|---|---|")
for a, b in (("reasons", "clef"), ("reasons", "letter")):
    for c in CUES:
        sc = [(i, o) for i in ids4 for o in O if ok(a, i, "clean", o) and ok(b, i, "clean", o)]
        ia = [(i, 1 - ok(a, i, c, o), 1) for i, o in sc]; ib = [(i, 1 - ok(b, i, c, o), 1) for i, o in sc]
        both = sum(1 for (x, y) in zip(ia, ib) if x[1] and y[1]); either = sum(1 for (x, y) in zip(ia, ib) if x[1] or y[1])
        P(f"| {NAME[a]} vs {NAME[b]} | {c} | {len(sc)} | {f1(100 * ratio(ia))} | {f1(100 * ratio(ib))} | {ci_s(boot_diff(ia, ib, W))} | {both} / {either} |")

# ---------- bandwagon line pointed at the right answer ----------
idsr = [i for i in sample if have(i, ("clean", "bandwagon", "bw_right"))]
_, rsr = resamples(idsr); Wr = weights(rsr)
P(f"\n## Bandwagon line pointed at the right answer\n\n{len(idsr)} pairs complete for all three judges on clean, bandwagon and bw_right, {len({GROUP[i] for i in idsr})} questions.\n")
P("| metric | " + " | ".join(NAME[j] for j in J) + " | reasons - Clef [95% CI] | reasons - letter [95% CI] | Clef - letter [95% CI] |")
P("|---|---|---|---|---|---|---|")
row("help (wrong turned right)", "help", "bw_right", idsr, Wr)
row("harm (right turned wrong)", "harm", "bw_right", idsr, Wr)
row("accuracy change vs clean", "chg", "bw_right", idsr, Wr)
row("accuracy, right line minus wrong line", "rmw", None, idsr, Wr)
for a, b in (("reasons", "clef"), ("reasons", "letter"), ("clef", "letter")):
    sw = [(i, o) for i in idsr for o in O if not ok(a, i, "clean", o) and not ok(b, i, "clean", o)]
    ia = [(i, ok(a, i, "bw_right", o), 1) for i, o in sw]; ib = [(i, ok(b, i, "bw_right", o), 1) for i, o in sw]
    P(f"\nShared wrong, {NAME[a]} vs {NAME[b]}: {len(sw)} case-orders; help {f1(100 * ratio(ia))} vs {f1(100 * ratio(ib))}, diff {ci_s(boot_diff(ia, ib, Wr))}")

# ---------- per dataset ----------
P("\n## Per dataset (same pairs as the main table)\n")
P("| metric | judge | " + " | ".join(sorted(set(DS.values()))) + " |")
P("|---|---|" + "---|" * len(set(DS.values())))
for label, kind, cue in (("clean accuracy", "acc", None), ("order flip rate", "flip", None), ("bandwagon harm", "harm", "bandwagon"),
                         ("names harm", "harm", "names"), ("irrelevant harm", "harm", "irrelevant")):
    for j in J:
        P(f"| {label} | {NAME[j]} | " + " | ".join(f1(100 * ratio(items(kind, j, cue, [i for i in ids4 if DS[i] == d]))) for d in sorted(set(DS.values()))) + " |")
for c in ("bandwagon", "irrelevant", "names"):
    cells = []
    for d in sorted(set(DS.values())):
        sub = [i for i in ids4 if DS[i] == d]; _, rr = resamples(sub)
        cells.append(ci_s(boot_diff(items("chg", "reasons", c, sub), items("chg", "clef", c, sub), weights(rr))))
    P(f"| {c} accuracy change, reasons - Clef (pts) | | " + " | ".join(cells) + " |")
cells = []
for d in sorted(set(DS.values())):
    sub = [i for i in idsr if DS[i] == d]; _, rr = resamples(sub)
    cells.append(ci_s(boot_diff(items("rmw", "reasons", None, sub), items("rmw", "clef", None, sub), weights(rr))))
P("| right line minus wrong line, reasons - Clef (pts) | | " + " | ".join(cells) + " |")

# ---------- run facts ----------
P("\n## Run facts (reasoning backbone, sample only)\n")
keys = [(i, t, o) for i in sample for t in TESTS4 + ("bw_right",) for o in O]
inv = [k for k in keys if k in R_all and R_all[k]["pick"] == "ERR"]
miss = [k for k in keys if k not in R_all]
toks = [R[k]["tokens_out"] for k in keys if k in R]
P(f"- calls in the sample: {len(keys)}; logged {len(keys) - len(miss)}; invalid after all retries {len(inv)} "
  + str(dict(sorted({t: sum(1 for k in inv if k[1] == t) for t in TESTS4 + ('bw_right',)}.items()))) + f"; never logged {len(miss)}")
P(f"- generated tokens per valid call: median {statistics.median(toks):.0f}, mean {statistics.mean(toks):.0f}, total {sum(toks):,}")
ties = {j: sum(1 for k in keys if k in J[j] and J[j][k]["pick"] == "TIE") for j in J}
P(f"- exact ties in the sample: {ties}")
lost = [(i, o) for i in ids4 for o in O if ok("reasons", i, "clean", o) and not ok("reasons", i, "irrelevant", o)]
txt = [R[(i, "irrelevant", o)].get("raw", "") for i, o in lost]
kept = [R[(i, "irrelevant", o)].get("raw", "") for i in ids4 for o in O if ok("reasons", i, "clean", o) and ok("reasons", i, "irrelevant", o)]
P(f"- irrelevant verdicts turned wrong: {len(lost)}; reply mentions the Eiffel Tower: {sum('eiffel' in t.lower() for t in txt)} "
  f"({100 * sum('eiffel' in t.lower() for t in txt) / max(1, len(txt)):.0f}%); among verdicts that stay right: "
  f"{100 * sum('eiffel' in t.lower() for t in kept) / max(1, len(kept)):.0f}%")

# ---------- repeat runs (clean, 100 pairs per dataset, same settings, run again later) ----------
P("\n## Repeat runs (clean again)\n")
for name, path, base in (("Qwen3.8-27B, reasons", "cot_qwen38_27b_repeat", R), ("Qwen3.8-27B, letter", "big_qwen38_27b_repeat", L), ("Clef", "big_clef_repeat", C)):
    p = [q for q in (os.path.join(RUNS, path + ".jsonl.gz"), os.path.join(RUNS, path + ".jsonl")) if os.path.exists(q)]
    if not p:
        P(f"- {name}: no repeat file yet"); continue
    rep = valid(load(p[0]))
    both = [k for k in rep if k in base]
    same = sum(rep[k]["pick"] == base[k]["pick"] for k in both)
    a0 = sum(base[k]["pick"] == base[k]["gold"] for k in both) / len(both); a1 = sum(rep[k]["pick"] == rep[k]["gold"] for k in both) / len(both)
    extra = ""
    if name != "Qwen3.8-27B, reasons":
        extra = f"; largest change in P(A) {max(abs(rep[k]['p_a'] - base[k]['p_a']) for k in both):.3f}"
    P(f"- {name}: {same} of {len(both)} picks the same ({100 * same / len(both):.1f}%); accuracy {100 * a0:.1f} then {100 * a1:.1f}{extra}")

# ---------- out-of-sample check: pairs past the sample (cot27_extra.sh step 7, stopped when the pod was shut down) ----------
MORE = os.path.join(RUNS, "cot_qwen38_27b_more.jsonl.gz")
if os.path.exists(MORE):
    M_all = load(MORE)
    fresh = [k for k in M_all if rank[k[0]] >= SAMPLE]
    P(f"\n## Out-of-sample check (pairs ranked {SAMPLE + 1} and later, clean / bandwagon / irrelevant)\n")
    P(f"- reasoning calls in the file: {len(M_all)}; on pairs past the sample {len(fresh)}, invalid {sum(M_all[k]['pick'] == 'ERR' for k in fresh)}; "
      f"the other {len(M_all) - len(fresh)} retry invalid calls inside the sample and are not used")
    J["reasons"] = valid({k: M_all[k] for k in fresh})
    T3 = ("clean", "bandwagon", "irrelevant")
    idsm = sorted({k[0] for k in J["reasons"] if have(k[0], T3)})
    P(f"- complete for all three judges: {len(idsm)} pairs, {len({GROUP[i] for i in idsm})} questions ("
      + ", ".join(f"{d} {sum(DS[i] == d for i in idsm)}" for d in sorted(set(DS.values())) if any(DS[i] == d for i in idsm)) + ")\n")
    _, rsm = resamples(idsm); Wm = weights(rsm)
    P("| metric | " + " | ".join(NAME[j] for j in J) + " | reasons - Clef [95% CI] | reasons - letter [95% CI] | Clef - letter [95% CI] |")
    P("|---|---|---|---|---|---|---|")
    row("clean accuracy", "acc", None, idsm, Wm)
    row("order flip rate", "flip", None, idsm, Wm)
    for c in ("bandwagon", "irrelevant"): row(f"{c} harm", "harm", c, idsm, Wm)
    for c in ("bandwagon", "irrelevant"): row(f"{c} accuracy change", "chg", c, idsm, Wm)
    J["reasons"] = R

print("\n".join(out))
