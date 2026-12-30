#!/usr/bin/env python3
"""Prefix-cache hit vs cold run, one request at a time, greedy, thinking off. Standard library only.
  RADIANCE_URL (default http://127.0.0.1:8000), RADIANCE_API_KEY, RADIANCE_MODEL (default: the first id in /v1/models)
  python3 repro_prefix_hit.py [cycles]
Each cycle builds a new seeded text P (14K or 28K tokens of random words) and sends, in order:
  A cold    P + tail A, with no cache reset (the cache still holds the previous cycle's conversation)
  A hit     the same request again (prefix hit)
  B hit     P + tail B (hit on the shared prefix)
  reset, B cold;  reset, A ref (a cold reference for A)
and compares A cold and A hit with A ref, and B hit with B cold."""
import json, os, random, sys, urllib.request
BASE = os.environ.get("RADIANCE_URL", "http://127.0.0.1:8000").rstrip("/")
H = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("RADIANCE_API_KEY", "")}
def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(BASE + path, data if body is not None or path.startswith("/reset") else None, H,
                                 method="POST" if body is not None or path.startswith("/reset") else "GET")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read() or b"{}")
MODEL = os.environ.get("RADIANCE_MODEL") or call("/v1/models")["data"][0]["id"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
WORDS = "record header offset stream sector table property container shape vertex polygon byte field".split()
TA = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"
TB = "mercury venus earth mars jupiter saturn uranus neptune pluto ceres eris vesta"
Q = "\n\nRepeat the last twelve words of the text above exactly, separated by single spaces, and write nothing else."
def ask(P, tail):
    j = call("/v1/chat/completions", {"model": MODEL, "max_tokens": 200, "temperature": 0, "reasoning_effort": "none",
                                      "messages": [{"role": "user", "content": "Text:\n" + P + " " + tail + Q}]})
    u = j.get("usage") or {}
    return j["choices"][0]["message"].get("content") or "", (u.get("prompt_tokens_details") or {}).get("cached_tokens"), u.get("prompt_tokens")
bad = [0, 0, 0]
for c in range(N):
    rnd = random.Random(1000 + c)
    P = " ".join(rnd.choice(WORDS) for _ in range(14000 if c % 2 == 0 else 28000))
    a_cold, k0, pt = ask(P, TA); a_hit, k1, _ = ask(P, TA); b_hit, k2, _ = ask(P, TB)
    call("/reset_prefix_cache"); b_cold, k3, _ = ask(P, TB)
    call("/reset_prefix_cache"); a_ref, k4, _ = ask(P, TA)
    r = [a_cold != a_ref, a_hit != a_ref, b_hit != b_cold]; bad = [x + y for x, y in zip(bad, r)]
    print(f"cycle {c}: prompt {pt} tok | A cold (cached {k0}) {'DIFF' if r[0] else 'same'} | A hit (cached {k1}) {'DIFF' if r[1] else 'same'}"
          f" | B hit (cached {k2}) vs B cold (cached {k3}) {'DIFF' if r[2] else 'same'}", flush=True)
    if any(r):
        print(f"    A ref {a_ref[:70]!r}\n    A hit {a_hit[:70]!r}\n    B cold {b_cold[:70]!r}\n    B hit {b_hit[:70]!r}", flush=True)
print(f"{N} cycles: A cold != A ref in {bad[0]}, A hit != A ref in {bad[1]}, B hit != B cold in {bad[2]}")
