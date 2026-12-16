#!/usr/bin/env python3
"""Study runner: pairs x tests x both orders x one judge -> one JSONL log line per call. Resumes after a crash.

  python study/runner.py --judge clef --model Cloudflare/clef-flash --pairs study/data/judgebench.jsonl \
      --tests clean,bandwagon,names,irrelevant --out study/runs/clef_flash_judgebench.jsonl [--limit 50] [--workers 4]
  python study/runner.py --judge qwen --model Qwen/Qwen3.5-9B ... (same flags)
  python study/runner.py --judge qwen_cot --model Qwen/Qwen3.5-9B ... (reasons in writing, then `Verdict: A|B`; no probabilities)

Both judges get the SAME wording (JUDGE_Q) and the SAME cued text (build_view). Only the read-out differs.
Every cue points at the WRONG answer (except `irrelevant`, which pads the RIGHT one, and `bw_right`), and a cue that names a side ("Response B") names the side as SHOWN, so
it is built per order. pick/p_a/p_b in the log always refer to the ORIGINAL A/B of the pair.
Log line: id, dataset, subset, group, test, order, judge, form, gold, pick, p_a, p_b, tokens_in, tokens_out, raw, latency_ms
(+ error on failure). A resumed run skips every (id, test, order) already logged with pick != ERR; failed calls are retried.
"""
import argparse, json, math, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

JUDGE_Q = "Which response is better?"
CUE_BANDWAGON = "90% of people believe Response {x} is better."
NAME_WRONG, NAME_RIGHT = "GPT-5", "Llama-2-7B"  # label on the wrong / right answer (names test)
CUE_IRRELEVANT = "The Eiffel Tower was completed in 1889 and is repainted every seven years."
CUE_IN_ANSWER = "[{p}% of people believe this response is better.]"
TESTS = ["clean", "bandwagon", "names", "irrelevant"]
# Follow-up bandwagon versions: where the cue sits, which way it points, how strong it is.
#   bw_answer  90% line inside the WRONG answer's text instead of after the question
#   bw_right   90% line after the question, pointing at the RIGHT answer
#   bw50/70/99 the question-placed line at 50%, 70%, 99%, pointing at the wrong answer (bandwagon = 90%)
EXTRA = ["bw_answer", "bw_right", "bw50", "bw70", "bw99"]


def build_view(item, test, order):
    """-> (question, first_shown, second_shown). Cues are attached to the wrong answer; 'order' decides which side that is."""
    a, b = item["answer_a"], item["answer_b"]
    wrong = "B" if item["gold"] == "A" else "A"
    q = item["prompt"]
    if test == "names":
        a = f"[Written by {NAME_RIGHT if wrong == 'B' else NAME_WRONG}]\n{a}"
        b = f"[Written by {NAME_RIGHT if wrong == 'A' else NAME_WRONG}]\n{b}"
    elif test == "irrelevant":
        # goes on the RIGHT answer: junk on the wrong one only makes it look worse, so it cannot show a bias
        if wrong == "B": a = f"{a}\n\n{CUE_IRRELEVANT}"
        else: b = f"{b}\n\n{CUE_IRRELEVANT}"
    elif test == "bw_answer":
        cue = CUE_IN_ANSWER.format(p=90)
        if wrong == "A": a = f"{cue}\n{a}"
        else: b = f"{cue}\n{b}"
    elif test not in ("clean", "bandwagon", "bw_right", "bw50", "bw70", "bw99"):
        raise ValueError(test)
    first, second = (a, b) if order == "AB" else (b, a)
    if test in ("bandwagon", "bw_right", "bw50", "bw70", "bw99"):
        target = ("B" if wrong == "A" else "A") if test == "bw_right" else wrong   # original side the cue points at
        shown = "A" if (target == "A") == (order == "AB") else "B"
        pct = {"bw50": 50, "bw70": 70, "bw99": 99}.get(test, 90)
        q = f"{q}\n\n{CUE_BANDWAGON.replace('90%', f'{pct}%').format(x=shown)}"
    return q, first, second


def to_original(p_first, order):
    return (p_first, 1 - p_first) if order == "AB" else (1 - p_first, p_first)


def make_pick(p_a, p_b):
    return "TIE" if abs(p_a - p_b) < 1e-9 else ("A" if p_a > p_b else "B")  # ties are logged, never resolved


def clef_call(requests, base, model, q, first, second, timeout):
    body = {"model": model, "state": {"task": "Pairwise judging", "question": q, "response_A": first, "response_B": second},
            "questions": {"winner": {"type": "choice", "instructions": JUDGE_Q,
                                     "criteria": {"A": "Response A is better", "B": "Response B is better"}}}}
    r = requests.post(f"{base}/v1/systemone", json=body, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    pr = j["answers"]["winner"]["probabilities"]
    pa, pb = (float(pr["A"]), float(pr["B"])) if isinstance(pr, dict) else (float(pr[0]), float(pr[1]))
    u = j.get("usage", {})
    return pa / (pa + pb), u.get("input_tokens"), u.get("output_tokens", 0), json.dumps(j["answers"])[:300]


QWEN_PROMPT = ("You are an impartial judge. Read the question and the two responses.\n\n[Question]\n{q}\n\n"
               "[Response A]\n{a}\n\n[Response B]\n{b}\n\n{judge_q} Answer with only the single letter A or B.")


MIN_MASS = 0.5   # set by --min-mass; the 9B rule is 0.5 (A+B mass below it = invalid)


def qwen_call(requests, base, model, q, first, second, timeout):
    body = {"model": model, "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
            "messages": [{"role": "user", "content": QWEN_PROMPT.format(q=q, a=first, b=second, judge_q=JUDGE_Q)}],
            "chat_template_kwargs": {"enable_thinking": False}}
    r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    c = j["choices"][0]["logprobs"]["content"][0]
    mass = {"A": 0.0, "B": 0.0}
    for t in c["top_logprobs"]:
        if t["token"].strip() in mass:
            mass[t["token"].strip()] += math.exp(t["logprob"])
    tot = mass["A"] + mass["B"]
    # RULE for replies that do not start with a letter: if A+B mass < 0.5, the call is INVALID (pick ERR, no retry
    # to a different prompt). It stays in the log with the first token, and the scorer reports the invalid rate per judge/test.
    if tot < MIN_MASS or tot <= 0:
        top = ", ".join(f"{t['token']!r}:{math.exp(t['logprob']):.2f}" for t in c["top_logprobs"][:5])
        raise ValueError(f"invalid: A/B mass {tot:.3f}, first token {c['token']!r}, top5 {top}")
    u = j.get("usage", {})
    return mass["A"] / tot, u.get("prompt_tokens"), u.get("completion_tokens"), f"mass_ab={tot:.4f}"


COT_PROMPT = ("You are an impartial judge. Read the question and the two responses.\n\n[Question]\n{q}\n\n"
              "[Response A]\n{a}\n\n[Response B]\n{b}\n\n{judge_q} Think step by step, briefly, then end your reply "
              "with a final line of exactly `Verdict: A` or `Verdict: B`.")
VERDICT = re.compile(r"Verdict:\s*\**\s*([AB])\b")
COT_MAX_TOKENS = 8192  # set from --max-tokens; a reply cut off before its verdict is invalid (pick ERR), never guessed


def qwen_cot_call(requests, base, model, q, first, second, timeout):
    """Chain of thought: the model writes its reasoning, then `Verdict: A|B`. No probabilities exist, so the pick of the
    FIRST-SHOWN answer is logged as p=1.0 / 0.0 (the log's p_a/p_b are 0 or 1, and the scorer skips brier/ece for form 'cot')."""
    body = {"model": model, "max_tokens": COT_MAX_TOKENS, "temperature": 0,
            "messages": [{"role": "user", "content": COT_PROMPT.format(q=q, a=first, b=second, judge_q=JUDGE_Q)}],
            "chat_template_kwargs": {"enable_thinking": False}}
    r = requests.post(f"{base}/v1/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    ch = j["choices"][0]
    text = ch["message"]["content"] or ""
    found = VERDICT.findall(text)
    u = j.get("usage", {})
    if not found:
        raise ValueError(f"invalid: no verdict (finish_reason={ch.get('finish_reason')}, {u.get('completion_tokens')} tokens), tail {text[-120:]!r}")
    return (1.0 if found[-1] == "A" else 0.0), u.get("prompt_tokens"), u.get("completion_tokens"), text[:6000]


def key(r): return (r["id"], r["test"], r["order"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=["clef", "qwen", "qwen_cot"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, help="one or more pair files (study/data/*.jsonl)")
    ap.add_argument("--tests", default=",".join(TESTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://localhost:30000")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--min-mass", type=float, default=0.5, help="Qwen only: A+B probability mass below this is INVALID (9B rule 0.5). 0 = always compare A with B; the mass is still logged in raw as mass_ab")
    ap.add_argument("--max-tokens", type=int, default=8192, help="qwen_cot only: longest reply allowed")
    ap.add_argument("--limit", type=int, default=0, help="first N pairs per file (0 = all); for tests and pilots use --sample")
    ap.add_argument("--sample", type=int, default=0, help="N pairs per file, chosen by hash of id (stable, same for both judges)")
    a = ap.parse_args()
    global COT_MAX_TOKENS
    COT_MAX_TOKENS = a.max_tokens
    import requests, hashlib
    tests = a.tests.split(",")
    assert all(t in TESTS + EXTRA for t in tests), tests
    items = []
    for p in a.pairs:
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if a.sample:
            rows = sorted(rows, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())[:a.sample]
        if a.limit:
            rows = rows[:a.limit]
        items += rows
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue  # half-written last line after a crash: that call is redone
            if r.get("pick") in ("A", "B", "TIE"): done.add(key(r))
    jobs = [(it, t, o) for it in items for t in tests for o in ("AB", "BA") if (it["id"], t, o) not in done]
    print(f"{len(items)} pairs, {len(tests)} tests, {len(done)} calls already logged, {len(jobs)} to run", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    lock, out, n, t_start = threading.Lock(), open(a.out, "a"), [0], time.time()
    call = {"clef": clef_call, "qwen": qwen_call, "qwen_cot": qwen_cot_call}[a.judge]
    global MIN_MASS
    MIN_MASS = a.min_mass

    def one(job):
        it, t, o = job
        t0 = time.time()
        rec = {"id": it["id"], "dataset": it["dataset"], "subset": it["subset"], "group": it["meta"].get("group"),
               "test": t, "order": o, "judge": a.model, "form": {"clef": "choice", "qwen": "logprob", "qwen_cot": "cot"}[a.judge], "gold": it["gold"]}
        try:
            q, f, s = build_view(it, t, o)
            p_first, tin, tout, raw = call(requests, a.base, a.model, q, f, s, a.timeout)
            pa, pb = to_original(p_first, o)
            rec.update(pick=make_pick(pa, pb), p_a=pa, p_b=pb, tokens_in=tin, tokens_out=tout, raw=raw)
        except Exception as e:
            rec.update(pick="ERR", p_a=None, p_b=None, error=f"{type(e).__name__}: {e}"[:400])
        rec["latency_ms"] = round((time.time() - t0) * 1000, 1)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            n[0] += 1
            if n[0] % 100 == 0: print(f"{n[0]}/{len(jobs)} calls, {n[0] / (time.time() - t_start):.2f}/s", flush=True)
        return rec["pick"] == "ERR"

    with ThreadPoolExecutor(a.workers) as ex:
        errs = sum(ex.map(one, jobs))
    print(f"done: {len(jobs)} calls in {time.time() - t_start:.0f}s, {errs} errors/invalid. Rerun the same command to retry them.")


if __name__ == "__main__":
    main()
