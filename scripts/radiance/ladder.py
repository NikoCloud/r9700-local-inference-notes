import json, sys, time, uuid, random, urllib.request
U, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SIZES = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2048, 8192, 32768, 131072]
random.seed(7)
words = "harbor signal copper meadow lantern quarry violet engine orchard canyon ember ledger falcon granite thicket compass ribbon tundra beacon parcel".split()
def text(n):  # ~1.3 tokens per word -> build generously, server reports real prompt tokens
    return " ".join(random.choice(words) + ("." if random.random() < .08 else "") for _ in range(int(n / 1.35)))
for size in SIZES:
    body = {"model": MODEL, "stream": True, "max_tokens": 256, "temperature": 0, "ignore_eos": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": f"[{uuid.uuid4().hex}] Read this and then write a long summary.\n\n" + text(size)}]}
    t0 = time.time(); first = None; n = 0; timings = {}; usage = {}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]": continue
            d = json.loads(line[5:])
            timings = d.get("timings") or timings; usage = d.get("usage") or usage
            for c in d.get("choices", []):
                dl = c.get("delta") or {}
                if dl.get("content") or dl.get("reasoning_content"):
                    n += 1; first = first or time.time()
    t1 = time.time(); pt = usage.get("prompt_tokens") or timings.get("prompt_n")
    row = {"size": size, "prompt_tokens": pt, "ttft_s": round(first - t0, 2),
           "pp_tok_s_server": round(timings.get("prompt_per_second") or 0), "pp_tok_s_ttft": round(pt / (first - t0)) if pt else None,
           "tg_tok_s_server": round(timings.get("predicted_per_second") or 0, 1), "tg_tok_s_wall": round(n / (t1 - first), 1) if n > 1 else None}
    print(json.dumps(row), flush=True); open(OUT, "a").write(json.dumps(row) + "\n")
