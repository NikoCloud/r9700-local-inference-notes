#!/usr/bin/env python3
"""TG by workload, for speculative-decoding sweeps. Chat endpoint, thinking off, temp 0, 2 reps.
usage: spec_sweep.py <label> <base_url>   (env BENCH_API_KEY). Appends to ~/projects/patches/spec-sweep.jsonl"""
import json, os, sys, time, urllib.request, uuid

LABEL, BASE = sys.argv[1], sys.argv[2]
HDRS = {"Content-Type": "application/json"}
if os.environ.get("BENCH_API_KEY"):
    HDRS["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
SRC = os.path.expanduser("~/projects/llama.cpp-pin")


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=HDRS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


cpp = open(f"{SRC}/tools/server/server-context.cpp", errors="ignore").read()
i = cpp.find("void create_checkpoint") if "void create_checkpoint" in cpp else len(cpp) // 3
chunk = cpp[i:i + 12000]
docs = open(f"{SRC}/tools/server/README.md", errors="ignore").read()
while len(docs) < 130000:
    docs += docs
WORK = {
    "code": ("Write a Python module implementing an LRU cache with per-entry TTL, thread safety, docstrings, "
             "and a full unittest suite. Code only.", 640),
    "prose": ("Write a 600-word short story about a lighthouse keeper who finds a radio that receives "
              "tomorrow's weather.", 640),
    "edit": ("Here is C++ code:\n\n```cpp\n" + chunk + "\n```\n\nReturn the same code unchanged except: rename the "
             "variable `slot` to `sl` everywhere. Output only the full code.", 900),
    "longdoc": (docs[:120000] + "\n\nSummarise the document above in about 400 words.", 640),
}
TEMPS = [float(x) for x in os.environ.get("SWEEP_TEMPS", "0,0.75,1").split(",")]
rows = []
for temp in TEMPS:
  for name, (prompt, mt) in WORK.items():
    for rep in range(2):
        tag = f"[req {uuid.uuid4().hex[:8]}] "  # fresh prompt each rep, so cache never helps TG
        t0 = time.time()
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": tag + prompt}], "max_tokens": mt,
                                          "temperature": temp, "chat_template_kwargs": {"enable_thinking": False}})
        wall = time.time() - t0
        t = r.get("timings") or {}
        u = r.get("usage") or {}
        n = t.get("predicted_n") or u.get("completion_tokens")
        row = {"label": LABEL, "temp": temp, "work": name, "rep": rep, "prompt_n": t.get("prompt_n") or u.get("prompt_tokens"),
               "tg_n": n, "tg_tps": round(t["predicted_per_second"], 1) if "predicted_per_second" in t else None,
               "pp_s": round(t.get("prompt_ms", 0) / 1000, 2), "draft_n": t.get("draft_n"),
               "draft_acc": t.get("draft_n_accepted"), "wall_s": round(wall, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
with open(os.path.expanduser("~/projects/patches/spec-sweep.jsonl"), "a") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
summ = {f"{w}@{t}": round(sum(r["tg_tps"] or 0 for r in rows if r["work"] == w and r["temp"] == t) / 2, 1) for t in TEMPS for w in WORK}
print("SUMMARY", LABEL, json.dumps(summ), flush=True)
