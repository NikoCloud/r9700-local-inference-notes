#!/usr/bin/env python3
"""Decode-focused concurrency: N simultaneous requests, short unique prompts (~250 tok), 512 forced tokens, temp 0.7.
usage: conc2.py <label> <base_url> [Ns]   -> ~/benchmarks/qwen4/rad/conc2-<label>.jsonl
agg_wall = all generated tokens / wall (what a user farm sees); agg_overlap = tokens generated while ALL N streams were
still running / that window (pure decode throughput at N); per-stream tg is the server's own decode figure."""
import json, sys, time, uuid, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
LABEL, URL = sys.argv[1], sys.argv[2]
NS = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 4, 8, 16]
OUT = f"~/benchmarks/nano-rad/conc2-{LABEL}.jsonl"
TOPICS = ["a lighthouse keeper", "a desert caravan", "a submarine crew", "a mountain village", "a jazz club", "a space station",
          "a fishing town", "a night train", "a bakery", "a chess tournament", "a rainforest camp", "an old library",
          "a harbor strike", "a winter festival", "a radio station", "a vineyard"]
def stream(i, n):
    body = {"model": "nano", "stream": True, "max_tokens": 512, "temperature": 0.7, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False}, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"[{uuid.uuid4().hex}] Write a long, detailed story about {TOPICS[i % 16]}. "
                          "Describe the setting, the people, and what happens over one eventful week. " * 3}]}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); stamps = []; timings = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("timings"): timings = d["timings"]
            for c in d.get("choices", []):
                if (c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("reasoning_content"): stamps.append(time.time())
    return {"t0": t0, "first": stamps[0] if stamps else None, "last": stamps[-1] if stamps else None, "chunks": len(stamps),
            "tg_n": timings.get("predicted_n") or len(stamps), "tg": round(timings.get("predicted_per_second") or 0, 1),
            "stamps": stamps}
for n in NS:
    time.sleep(3)
    T0 = time.time()
    with ThreadPoolExecutor(n) as ex: res = list(ex.map(lambda i: stream(i, n), range(n)))
    wall = time.time() - T0
    toks = sum(r["tg_n"] for r in res)
    # overlap window: from the last stream's first token to the first stream's last token
    a = max(r["first"] for r in res); b = min(r["last"] for r in res)
    chunks_in = sum(sum(1 for s in r["stamps"] if a <= s <= b) for r in res)
    tok_per_chunk = toks / max(1, sum(r["chunks"] for r in res))
    ov = chunks_in * tok_per_chunk / (b - a) if b > a else None
    ttft = sorted(round(r["first"] - r["t0"], 2) for r in res)
    row = {"label": LABEL, "n": n, "wall": round(wall, 1), "agg_wall": round(toks / wall, 1), "agg_overlap": round(ov, 1) if ov else None,
           "overlap_s": round(b - a, 1), "ttft_min_max": [ttft[0], ttft[-1]], "per_stream_tg": [r["tg"] for r in res]}
    print(json.dumps(row), flush=True); open(OUT, "a").write(json.dumps(row) + "\n")
