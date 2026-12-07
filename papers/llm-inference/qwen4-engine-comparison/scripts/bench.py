#!/usr/bin/env python3
"""pp/tg-style benchmark against an OpenAI-compatible endpoint, one request at a time.

  pp tok/s ~= prompt_tokens / TTFT      tg tok/s = (completion_tokens - 1) / (t_last - t_first)

Each run gets a random nonce at the start of the prompt so the server's prompt cache never hits.
Writes raw/<id>.txt (human readable) and results/<id>.json (read by build-report.py).

usage: K=<api key> python3 -I bench.py --id <slug> --label "<short label>" [--url URL] [--runs 5]
         [--meta key=value ...]      e.g. --meta engine=strata-q4-lite-0.1.74 --meta gpus=1
"""
import argparse, datetime, json, os, random, statistics, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

FILLER = ("The history of the printing press spans several centuries and continents, beginning with "
          "woodblock printing in East Asia and culminating in movable metal type in Europe. ")
PROSE_TASK = "Write a detailed, original essay about lighthouses and the people who kept them."
CODE_TASK = ("Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, "
             "with docstrings and unit tests.")

# name, target prompt tokens (the first ~22-tok/rep guess; real counts are ~1.4x and are recorded), task, max_tokens
SUITE = [
    ("pp512/tg128 prose", 512, PROSE_TASK, 128),
    ("pp512/tg128 code", 512, CODE_TASK, 128),
    ("pp512/tg512 prose", 512, PROSE_TASK, 512),
    ("pp4096/tg128 prose", 4096, PROSE_TASK, 128),
]


def build(target_tokens, task):
    reps = max(1, target_tokens // 22)
    nonce = f"[session {random.getrandbits(64):016x}]\n"
    return nonce + FILLER * reps + "\n\nIgnore the text above. " + task


def run(url, key, prompt, max_tokens):
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0.7, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(url, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.perf_counter(); t_first = t_last = None; usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    ttft = t_first - t0
    return {"prompt_tokens": pt, "gen_tokens": ct,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "ttft_s": round(ttft, 4), "pp_tps": round(pt / ttft, 1),
            "tg_tps": round((ct - 1) / (t_last - t_first), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--meta", action="append", default=[])
    a = ap.parse_args()
    key = os.environ["K"]
    meta = dict(m.split("=", 1) for m in a.meta)

    run(a.url, key, build(64, PROSE_TASK), 16)  # warmup
    tests, lines = [], []
    for name, target, task, max_tokens in SUITE:
        runs = [run(a.url, key, build(target, task), max_tokens) for _ in range(a.runs)]
        med = lambda k: statistics.median(r[k] for r in runs)
        t = {"name": name, "prompt_tokens": runs[0]["prompt_tokens"], "gen_tokens": med("gen_tokens"),
             "cached": med("cached"), "ttft_s": round(med("ttft_s"), 3), "pp_tps": round(med("pp_tps"), 1),
             "tg_tps": round(med("tg_tps"), 1), "tg_min": min(r["tg_tps"] for r in runs),
             "tg_max": max(r["tg_tps"] for r in runs), "runs": runs}
        tests.append(t)
        line = (f"{name:<18} prompt={t['prompt_tokens']:>5} gen={t['gen_tokens']:>5.0f} cached={t['cached']:>3.0f}  "
                f"TTFT={t['ttft_s']:6.2f}s  pp={t['pp_tps']:7.1f} tok/s  tg={t['tg_tps']:6.1f} tok/s  "
                f"(tg range {t['tg_min']:.1f}-{t['tg_max']:.1f})")
        lines.append(line); print(line, flush=True)

    res = {"id": a.id, "label": a.label, "date": datetime.date.today().isoformat(), "url": a.url,
           "runs_per_test": a.runs, "meta": meta, "tests": tests}
    (HERE / "results").mkdir(exist_ok=True); (HERE / "raw").mkdir(exist_ok=True)
    (HERE / "results" / f"{a.id}.json").write_text(json.dumps(res, indent=1))
    (HERE / "raw" / f"{a.id}.txt").write_text("\n".join(lines) + "\n")
    print(f"wrote results/{a.id}.json and raw/{a.id}.txt; run build-report.py to refresh report.html")


if __name__ == "__main__":
    sys.exit(main())
