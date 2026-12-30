#!/usr/bin/env python3
"""PP/TG + coherence check against a running llama-server (no llama-bench).

usage: agent1_bench.py <label> [base_url]
Writes ~/projects/patches/bench-<label>.json and prints a table.
"""
import glob, json, os, sys, time, uuid, urllib.request

LABEL = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080"
SIZES = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [8192, 15360, 30720, 153600]
REPS = 2
N_GEN = 256
SRC = os.path.expanduser("~/projects/llama.cpp-pin")
OUT = os.path.expanduser(f"~/projects/patches/bench-{LABEL}.json")


HDRS = {"Content-Type": "application/json"}
if os.environ.get("BENCH_API_KEY"):  # Radiance needs a bearer key; llama-server ignores it
    HDRS["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]


def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers=HDRS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def filler_tokens(n_needed):
    files = sorted(glob.glob(f"{SRC}/docs/**/*.md", recursive=True)) + \
            sorted(glob.glob(f"{SRC}/tools/**/*.md", recursive=True))
    text = "\n\n".join(open(f, errors="ignore").read() for f in files)
    toks = post("/tokenize", {"content": text})["tokens"]
    while len(toks) < n_needed:
        toks = toks + toks
    return toks


def detok(toks):
    return post("/detokenize", {"tokens": toks})["content"]


def speed_runs(filler):
    rows = []
    q = "\n\nIn one paragraph, what is the document above mostly about?\n\nAnswer:"
    for size in SIZES:
        for rep in range(REPS):
            tag = f"[run {uuid.uuid4().hex}]\n"  # unique first tokens -> no prompt-cache reuse
            budget = size - len(post("/tokenize", {"content": tag + q})["tokens"])
            prompt = tag + detok(filler[:budget]) + q
            t0 = time.time()
            r = post("/completion", {"prompt": prompt, "n_predict": N_GEN, "temperature": 0,
                                     "ignore_eos": True, "cache_prompt": True})
            wall = time.time() - t0
            t = r["timings"]
            row = {"size": size, "rep": rep, "prompt_n": t["prompt_n"],
                   "pp_tps": round(t["prompt_per_second"], 1), "pp_s": round(t["prompt_ms"] / 1000, 2),
                   "tg_n": t["predicted_n"], "tg_tps": round(t["predicted_per_second"], 2),
                   "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
                   "wall_s": round(wall, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def chat(msgs, max_tokens=400):
    r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": max_tokens,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    return r["choices"][0]["message"]["content"].strip()


def coherence(filler):
    out = {}
    out["arith"] = chat([{"role": "user", "content": "What is 17 * 23? Reply with just the number."}])
    out["fact"] = chat([{"role": "user", "content": "Name the capital of Australia and one sentence about it."}])
    out["code"] = chat([{"role": "user", "content": "Write a Python function is_prime(n). Code only, no explanation."}])
    out["es"] = chat([{"role": "user", "content": "Translate to Spanish: 'The boat arrived late because of the storm.'"}])
    # needle at ~60% of a 30K-token context
    hay = detok(filler[:30000])
    cut = int(len(hay) * 0.6)
    needle = "\n\nIMPORTANT NOTE: the vault access code is AMBER-7319.\n\n"
    tag = f"[run {uuid.uuid4().hex}]\n"
    out["needle_30k"] = chat([{"role": "user", "content": tag + hay[:cut] + needle + hay[cut:] +
                               "\n\nWhat is the vault access code mentioned in the text above? Reply with just the code."}], 50)
    for k, v in out.items():
        print(f"--- {k}\n{v}", flush=True)
    return out


def main():
    try:
        props = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/props", headers=HDRS)))
    except Exception as e:  # not every engine has llama-server's /props
        props = {"build_info": f"unknown ({e.__class__.__name__})"}
    print("build:", props.get("build_info"), flush=True)
    filler = filler_tokens(max(SIZES) + 2000)
    print("filler tokens:", len(filler), flush=True)
    res = {"label": LABEL, "build": props.get("build_info"), "time": time.ctime()}
    res["coherence"] = coherence(filler)
    res["speed"] = speed_runs(filler)
    json.dump(res, open(OUT, "w"), indent=1)
    print("\nsize    pp_tps  tg_tps  (mean of reps)")
    for s in SIZES:
        rr = [r for r in res["speed"] if r["size"] == s]
        print(f"{s:>7} {sum(r['pp_tps'] for r in rr)/len(rr):>7.1f} {sum(r['tg_tps'] for r in rr)/len(rr):>7.2f}")
    print("saved", OUT)


main()
