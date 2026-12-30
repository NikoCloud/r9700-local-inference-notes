#!/usr/bin/env python3
"""Engine-agnostic A/B bench (llama.cpp and Radiance both return llama.cpp-style `timings`).
usage: ab.py <label> <base_url> <mode...>   modes: grid | stress | ladder | conc | vram
grid  : 3 UV (-50,-80,-120) x 3 MCLK (1359,1258,1158) on the R9700 via the LACT socket; decode 512 x3,
        prefill 9k and 32k at each point. Restores -120 mV / 1359 on exit (production since 2026-12-04).
stress: at -120 mV / 1359: 4 x 64k + 1 x 128k prefills. ladder: 2k/8k/32k/128k, 512 forced, 2 reps.
conc  : N=1,2,4,8 at 8k prompt, 256 forced. Appends JSON lines to ~/benchmarks/arch_ab/<label>.jsonl"""
import socket, json, time, subprocess, urllib.request, re, atexit, threading, glob, sys, uuid
from concurrent.futures import ThreadPoolExecutor
LABEL, URL, MODES = sys.argv[1], sys.argv[2], sys.argv[3:]
ID = "1002:7551-148C:2443-0000:11:00.0"; SYS = "/sys/bus/pci/devices/0000:11:00.0"; HW = glob.glob(f"{SYS}/hwmon/hwmon*")[0]
OUT = f"~/benchmarks/arch_ab/{LABEL}.jsonl"
def rec(o):
    o.update(label=LABEL, t=time.strftime("%T")); open(OUT, "a").write(json.dumps(o) + "\n")
def lact(o):
    s = socket.socket(socket.AF_UNIX); s.connect("/run/lactd.sock"); s.sendall((json.dumps(o)+"\n").encode()); b = b""
    while not b.endswith(b"\n"):
        d = s.recv(65536)
        if not d: break
        b += d
    return json.loads(b)
def live():
    t = open(f"{SYS}/pp_od_clk_voltage").read()
    return int(re.search(r"OD_VDDGFX_OFFSET:\s*\n(-?\d+)", t).group(1)), int(re.search(r"OD_MCLK:\s*\n0:.*\n1:\s*(\d+)", t).group(1))
def setc(kind, v):
    if (live()[0] if kind == "voltage_offset" else live()[1]) == v: return
    r = lact({"command": "set_clocks_value", "args": {"id": ID, "command": {"type": kind, "value": v}}})
    if r.get("status") != "ok": raise SystemExit(f"set {kind} {v} failed: {r}")
    time.sleep(1); c = lact({"command": "confirm_pending_config", "args": {"command": "confirm"}})
    if c.get("status") != "ok": raise SystemExit(f"confirm failed: {c}")
    time.sleep(3)
def klog(): return subprocess.run("journalctl -k -b --no-pager --since '-30min' | grep -iE 'overdrive|page fault|gpu reset|ring .* timeout|amdgpu.*error' | tail -5", shell=True, capture_output=True, text=True).stdout.strip()
def idle():
    for _ in range(120):
        busy = False
        try: busy = any(x.get("is_processing") for x in json.load(urllib.request.urlopen(URL+"/slots", timeout=5)))
        except Exception:
            try:
                m = urllib.request.urlopen(URL+"/metrics", timeout=5).read().decode()
                busy = any(float(v) > 0 for v in re.findall(r'^\S*(?:requests?_running|num_requests_running|running_requests)\S*\s+([0-9.]+)', m, re.M))
            except Exception: pass
        if not busy: return
        print("  waiting: server busy (agent-1/agent-2?)", flush=True); time.sleep(5)
import os
AUTH = {"Authorization": "Bearer " + os.environ["BENCH_API_KEY"]} if os.environ.get("BENCH_API_KEY") else {}
def post(body, timeout=1800):
    r = urllib.request.Request(URL+"/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **AUTH})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
class Sampler:
    def __enter__(self):
        self.s = []; self.go = True
        def run():
            while self.go:
                try: self.s.append((int(open(f"{HW}/freq1_input").read())//1000000, int(open(f"{HW}/power1_average").read())//1000000, int(open(f"{HW}/temp2_input").read())//1000, int(open(f"{HW}/freq2_input").read())//1000000, int(open(f"{HW}/in0_input").read())))
                except Exception: pass
                time.sleep(0.25)
        self.t = threading.Thread(target=run); self.t.start(); return self
    def __exit__(self, *a): self.go = False; self.t.join()
    def stats(self):
        x = self.s[len(self.s)//5:] or self.s
        return {"sclk": sum(r[0] for r in x)//len(x), "watts": sum(r[1] for r in x)//len(x), "tj_max": max(r[2] for r in x),
                "mclk_load": max(set(r[3] for r in x), key=[r[3] for r in x].count), "vddgfx_mv": sum(r[4] for r in x)//len(x)} if x else {}
FILL = "The river bends past the old mill and the town wakes slowly. "   # ~13 tok
def chat(content, mt, forced=True):
    body = {"model": "default", "messages": [{"role": "user", "content": f"[{uuid.uuid4().hex[:8]}] " + content}], "max_tokens": mt,
            "temperature": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    if forced: body["ignore_eos"] = True
    with Sampler() as S: d = post(body)
    t = d.get("timings") or {}; u = d.get("usage") or {}
    return {"pp_n": t.get("prompt_n") or u.get("prompt_tokens"), "pp": round(t.get("prompt_per_second") or 0, 1),
            "tg_n": t.get("predicted_n") or u.get("completion_tokens"), "tg": round(t.get("predicted_per_second") or 0, 2),
            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"), **S.stats(), "text": d["choices"][0]["message"].get("content") or ""}
STORY = "Write a long story about a lighthouse keeper."
def point(uv, mc):
    idle(); tg = []
    for i in range(3):
        r = chat(STORY, 512); tg.append(r["tg"]); print(f"  uv{uv} mc{mc} tg{i}: {r['tg']} tok/s acc={r['draft_acc']}/{r['draft_n']} sclk {r.get('sclk')} {r.get('watts')}W tj{r.get('tj_max')}", flush=True)
    VER = {"od_programmed": live(), "mclk_under_load": r.get("mclk_load"), "vddgfx_mv_decode": r.get("vddgfx_mv"), "sclk_decode": r.get("sclk"),
           "od_upload_failures": subprocess.run("journalctl -k -b --no-pager | grep -c 'Failed to upload overdrive'", shell=True, capture_output=True, text=True).stdout.strip()}
    VER["took"] = abs((r.get("mclk_load") or 0) - (mc - 1)) <= 2 and VER["od_programmed"] == (uv, mc) and VER["od_upload_failures"] == "0"
    print(f"  VERIFY uv{uv} mc{mc}: {VER}" + ("" if VER["took"] else "   <<< SETTING DID NOT TAKE"), flush=True)
    sample = r["text"]; idle(); p9 = chat(FILL*700 + "\nSummarize in one word.", 1, False); idle(); p32 = chat(FILL*2500 + "\nSummarize in one word.", 1, False)
    print(f"  uv{uv} mc{mc} pp9k {p9['pp']} ({p9.get('sclk')} MHz {p9.get('watts')}W)  pp32k {p32['pp']} ({p32.get('sclk')} MHz tj{p32.get('tj_max')})", flush=True)
    print("   text:", sample[:140].replace("\n", " "), "...", sample[-100:].replace("\n", " "), flush=True)
    rec({"mode": "grid", "uv": uv, "mclk": mc, "live": live(), "tg": tg, "tg_avg": round(sum(tg)/3, 2), "pp9k": p9["pp"], "pp32k": p32["pp"],
         "verify": VER, "pp32k_sclk": p32.get("sclk"), "pp32k_vddgfx": p32.get("vddgfx_mv"), "pp32k_watts": p32.get("watts"), "pp32k_tj": p32.get("tj_max"), "text_tail": sample[-200:]})
restored = {"v": False}
def restore():
    if not restored["v"] and ("grid" in MODES or "stress" in MODES):
        setc("voltage_offset", -120); setc("max_memory_clock", 1359); restored["v"] = True; print("== restored", live(), flush=True)
atexit.register(restore)
print(f"== {LABEL} {URL} modes={MODES} start {time.strftime('%T')} live={live()} load={open('/proc/loadavg').read().split()[:3]}", flush=True)
for mode in MODES:
    if mode == "vram":
        v = {p: (int(open(f'/sys/bus/pci/devices/{p}/mem_info_vram_used').read())//1048576) for p in ("0000:11:00.0", "0000:14:00.0")}
        print("  vram MiB", v, flush=True); rec({"mode": "vram", "vram_mib": v})
    if mode == "grid":
        for uv in (-50, -80, -120):
            setc("voltage_offset", uv)
            for mc in (1359, 1258, 1158):
                setc("max_memory_clock", mc); point(uv, mc)
        setc("max_memory_clock", 1359)
        print("  kernel log:", klog() or "clean", flush=True)
    if mode == "stress":
        setc("voltage_offset", -120); setc("max_memory_clock", 1359)
        for n, rep in [(5000, "64k")]*4 + [(10000, "128k")]:
            idle(); r = chat(FILL*n + "\nSummarize in one word.", 1, False)
            print(f"  stress pp{rep}: {r['pp']} tok/s over {r['pp_n']} | sclk {r.get('sclk')} {r.get('watts')}W tj{r.get('tj_max')} reply={r['text'][:12]!r}", flush=True)
            rec({"mode": "stress", "size": rep, **{k: v for k, v in r.items() if k != "text"}})
        k = klog(); print("  kernel log:", k or "clean", flush=True); rec({"mode": "stress_klog", "klog": k})
        setc("voltage_offset", -80)
    if mode == "ladder":
        for size, rep in [(2048, 160), (8192, 630), (32768, 2520), (131072, 10080)]:
            for i in range(2):
                idle(); r = chat(FILL*rep + "\nNow write a long story about the town.", 512)
                print(f"  ladder ~{size}: pp {r['pp']} over {r['pp_n']}  tg {r['tg']} acc={r['draft_acc']}/{r['draft_n']}  tj{r.get('tj_max')}", flush=True)
                rec({"mode": "ladder", "size": size, "rep": i, **{k: v for k, v in r.items() if k != "text"}, "text_tail": r["text"][-200:]})
    if mode == "conc":
        for n in (1, 2, 4, 8):
            idle(); prompts = [FILL*630 + f"\nStream {j}: now write a long story about the town." for j in range(n)]
            t0 = time.time()
            with ThreadPoolExecutor(n) as ex: res = list(ex.map(lambda p: chat(p, 256), prompts))
            wall = time.time() - t0; agg = sum(r["tg_n"] or 0 for r in res) / wall
            print(f"  conc N={n}: wall {wall:.1f}s agg {agg:.1f} tok/s  per-stream tg {[r['tg'] for r in res]}", flush=True)
            rec({"mode": "conc", "n": n, "wall": round(wall, 1), "agg": round(agg, 1), "per_stream_tg": [r["tg"] for r in res], "per_stream_pp": [r["pp"] for r in res],
                 "tails": [r["text"][-120:] for r in res]})
print(f"== done {time.strftime('%T')}", flush=True)
