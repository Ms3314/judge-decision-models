#!/usr/bin/env python3
"""Run the reasoning-Qwen (chain of thought) judge through OpenRouter, with the SAME prompts, cues and log format as
study/runner.py, so score.py and the audit script read the output unchanged.

  export OPENROUTER_API_KEY=...  or save it in ~/.config/openrouter/key (chmod 600); the script never prints it
  python3 study/openrouter_run.py --check                                   # 12 calls: thinking off? verdict parses? cost?
  python3 study/openrouter_run.py --sample 40 --tests clean,bw_right        # serving check against the main run
  python3 study/openrouter_run.py --tests bw_right                          # the paper's run: 3,646 pairs x 2 orders
  python3 study/openrouter_run.py --tests bw_right --max-tokens 32768 --raw-limit 0   # retry replies with no verdict

The paper's log is logs/9b_reasoning_rightline/cot_qwen35_9b_openrouter_rightline.jsonl.gz (the commands above,
gzipped); score it with scoring/score_bwright.py. Needs study/data from fetch_data.py and the `requests` package.

Wording comes from the repo's runner.py (imported, never edited): COT_PROMPT, build_view, to_original, make_pick, VERDICT.
Resumes after a crash: finished calls in --out are skipped. Stops when the estimated spend passes --budget.
"""
import argparse, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

REPO_STUDY = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("JDM_DATA", os.path.join(REPO_STUDY, "data"))  # made by fetch_data.py
sys.path.insert(0, REPO_STUDY)
import runner  # the paper's own runner: same wording, same cue construction

MODEL = "qwen/qwen3.5-9b"
LOG_JUDGE = "Qwen/Qwen3.5-9B"  # name in the log, so scoring matches the A40 runs
URL = "https://openrouter.ai/api/v1/chat/completions"


def body_for(q, first, second, max_tokens, provider_order, quant):
    return {"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": runner.COT_PROMPT.format(q=q, a=first, b=second, judge_q=runner.JUDGE_Q)}],
            "reasoning": {"enabled": False},  # the A40 runs used enable_thinking=False
            "provider": {"order": provider_order, "allow_fallbacks": False, "quantizations": [quant],
                         "require_parameters": True}}


def call(requests, key, body, timeout):
    for attempt in range(6):
        r = requests.post(URL, json=body, timeout=timeout,
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 3)); continue
        r.raise_for_status()
        j = r.json()
        if "error" in j:  # OpenRouter sometimes returns 200 with an error object
            time.sleep(min(60, 2 ** attempt * 3)); continue
        return j
    raise RuntimeError("gave up after 6 tries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default="clean,bandwagon,bw_right")
    ap.add_argument("--out", default=os.path.join(REPO_STUDY, "runs", "cot_qwen35_9b_openrouter_rightline.jsonl"))
    ap.add_argument("--provider", default="primeintellect/flex,primeintellect/bf16", help="endpoint tags in order of preference, comma-separated. flex is half price; bf16 matches the A40 runs. No other provider is allowed.")
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--raw-limit", type=int, default=6000, help="characters of each reply kept in the log (6000 = same as the A40 runs; 0 = keep the whole reply)")
    ap.add_argument("--sample", type=int, default=0, help="N pairs per file, chosen by hash of id (same rule as runner.py)")
    ap.add_argument("--check", action="store_true", help="12 calls on 2 pairs, print everything that matters, then stop")
    ap.add_argument("--budget", type=float, default=6.0, help="stop when estimated spend passes this many dollars")
    ap.add_argument("--price-in", type=float, default=0.0425, help="$ per million input tokens (primeintellect/flex; use 0.085 for primeintellect/bf16)")
    ap.add_argument("--price-out", type=float, default=0.0625, help="$ per million output tokens (flex; 0.125 for bf16)")
    a = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    kf = os.path.expanduser("~/.config/openrouter/key")
    if not key and os.path.isfile(kf):
        key = open(kf).read().strip()  # created by the user; never printed or logged
    if not key:
        sys.exit("No key found. Set OPENROUTER_API_KEY, or save the key in ~/.config/openrouter/key (chmod 600).")
    import requests
    tests = a.tests.split(",")
    assert all(t in runner.TESTS + runner.EXTRA for t in tests), tests
    excluded = set(open(os.path.join(REPO_STUDY, "mtbench_excluded.txt")).read().split())
    items = []
    for f in ["judgebench", "rmbench", "llmbar", "mtbench", "rewardbench2"]:
        rows = [json.loads(l) for l in open(os.path.join(DATA, f + ".jsonl")) if l.strip()]
        rows = [r for r in rows if r["id"] not in excluded]
        if a.sample:
            rows = sorted(rows, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest())[:a.sample]
        items += rows
    if a.check:
        items, a.workers = items[:2], 2
    order = a.provider.split(",")
    done = set()
    if os.path.exists(a.out) and not a.check:
        for l in open(a.out):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if r.get("pick") in ("A", "B", "TIE"): done.add(runner.key(r))
    jobs = [(it, t, o) for it in items for t in tests for o in ("AB", "BA") if (it["id"], t, o) not in done]
    if a.check: jobs = jobs[:12]
    est_in, est_out = 850 * len(jobs) / 1e6, 700 * len(jobs) / 1e6
    print(f"{len(items)} pairs, tests {tests}, {len(done)} already logged, {len(jobs)} to run; "
          f"expected cost about ${est_in * a.price_in + est_out * a.price_out:.2f} (budget ${a.budget:.2f})", flush=True)
    out_path = a.out if not a.check else a.out.replace(".jsonl", "_check.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    lock, out, n, spent, stop = threading.Lock(), open(out_path, "a"), [0], [0.0], [False]
    t_start = time.time()

    def one(job):
        if stop[0]: return None
        it, t, o = job
        t0 = time.time()
        rec = {"id": it["id"], "dataset": it["dataset"], "subset": it["subset"], "group": it["meta"].get("group"),
               "test": t, "order": o, "judge": LOG_JUDGE, "form": "cot", "gold": it["gold"], "backend": "openrouter"}
        try:
            q, f, s = runner.build_view(it, t, o)
            j = call(requests, key, body_for(q, f, s, a.max_tokens, order, a.quant), a.timeout)
            ch, u = j["choices"][0], j.get("usage", {})
            text = ch["message"].get("content") or ""
            found = runner.VERDICT.findall(text)
            rec["provider"] = j.get("provider")
            rec["reasoning_tokens"] = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
            rec["finish_reason"] = ch.get("finish_reason")
            if not found:
                rec["raw_invalid"] = text if a.raw_limit == 0 else text[:a.raw_limit]  # keep the reply that never reached a verdict
                raise ValueError(f"invalid: no verdict (finish_reason={ch.get('finish_reason')}, {u.get('completion_tokens')} tokens), tail {text[-120:]!r}")
            pa, pb = runner.to_original(1.0 if found[-1] == "A" else 0.0, o)
            rec.update(pick=runner.make_pick(pa, pb), p_a=pa, p_b=pb, tokens_in=u.get("prompt_tokens"),
                       tokens_out=u.get("completion_tokens"), raw=text if a.raw_limit == 0 else text[:a.raw_limit], raw_chars=len(text))
            with lock:
                rec["cost"] = u.get("cost")  # exact dollars charged, when OpenRouter reports it
                spent[0] += u["cost"] if isinstance(u.get("cost"), (int, float)) else (u.get("prompt_tokens") or 0) * a.price_in / 1e6 + (u.get("completion_tokens") or 0) * a.price_out / 1e6
                if spent[0] > a.budget: stop[0] = True
        except Exception as e:
            rec.update(pick="ERR", p_a=None, p_b=None, error=f"{type(e).__name__}: {e}"[:400])
        rec["latency_ms"] = round((time.time() - t0) * 1000, 1)
        with lock:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            n[0] += 1
            if n[0] % 100 == 0 or a.check:
                print(f"{n[0]}/{len(jobs)} calls, spent about ${spent[0]:.3f}, {n[0] / (time.time() - t_start):.2f}/s", flush=True)
        return rec

    with ThreadPoolExecutor(a.workers) as ex:
        recs = [r for r in ex.map(one, jobs) if r]
    errs = sum(r["pick"] == "ERR" for r in recs)
    print(f"done: {len(recs)} calls, {errs} errors/invalid, estimated spend ${spent[0]:.3f}" + (" (STOPPED: budget reached)" if stop[0] else ""))
    if a.check:
        provs = {r.get("provider") for r in recs}; rt = [r.get("reasoning_tokens") for r in recs]
        print("providers that answered:", provs)
        print("reasoning tokens per call (must be 0 or None):", rt)
        print("finish reasons:", [r.get("finish_reason") for r in recs])
        print("tokens_out:", [r.get("tokens_out") for r in recs])
        for r in recs[:2]: print(r["id"], r["test"], r["order"], "pick", r["pick"], "gold", r["gold"], "| tail:", (r.get("raw") or r.get("error", ""))[-140:].replace("\n", " "))
    else:
        print("Rerun the same command to retry the invalid ones.")


if __name__ == "__main__":
    main()
