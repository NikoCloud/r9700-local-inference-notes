"""Draws the front-page charts from data/radiance (light and dark SVG each).
usage: python scripts/radiance/build_charts.py   -> data/radiance/charts/*.svg   (stdlib only)"""
import json, math, pathlib, statistics as st
R = pathlib.Path(__file__).resolve().parents[2]; D = R / "data/radiance"; OUT = D / "charts"; OUT.mkdir(exist_ok=True)
Q, T, N = D / "qwen4-35b-a3b", D / "two-r9700", D / "27b-one-card"
THEMES = {"light": dict(bg="#ffffff", ink="#191919", sub="#666666", grid="#e6e6e6", s=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]),
          "dark": dict(bg="#191919", ink="#efefef", sub="#9c9c9c", grid="#383838", s=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"])}
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""

def rows(p): return [json.loads(l) for l in open(p, encoding="utf8") if l.strip()]
def ladder(p):                       # ab.py ladders: mean prefill per depth
    d = {}
    for r in rows(p):
        if r.get("mode") == "ladder": d.setdefault(r["size"], []).append(r["pp"])
    return {k: st.mean(v) for k, v in d.items()}
def ladder2(p): return {r["size"]: r["pp_tok_s_server"] for r in rows(p)}   # ladder.py
def conc(p):                         # conc_short.py: decode total while every chat is writing
    d = {}
    for r in rows(p):
        if r.get("agg_overlap"): d.setdefault(r["n"], []).append(r["agg_overlap"])
    return {k: st.mean(v) for k, v in d.items()}

def t(x, y, s, c, size=13, anchor="start", weight=400):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:.1f}" y="{y:.1f}" fill="{c}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
def save(name, w, h, title, desc, body):
    for mode, th in THEMES.items():
        (OUT / f"{name}-{mode}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" {FONT}><title>{title}</title>'
            f'<desc>{desc}</desc><rect width="{w}" height="{h}" rx="8" fill="{th["bg"]}"/>' + body(th) + "</svg>\n", encoding="utf8", newline="\n")

def bars(name, title, sub, data, keys, xmax, step):
    w, x0, x1, top, rh = 860, 330, 790, 104, 32
    h = top + rh * len(data) + 44
    def body(th):
        b = [t(24, 34, title, th["ink"], 18, weight=600), t(24, 56, sub, th["sub"])]
        kx = 24
        for i, k in enumerate(keys):
            b += [f'<rect x="{kx}" y="70" width="12" height="12" rx="3" fill="{th["s"][i]}"/>', t(kx + 18, 81, k, th["sub"])]; kx += 34 + 7.2 * len(k)
        bot = top + rh * len(data)
        for v in range(0, xmax + 1, step):
            x = x0 + (x1 - x0) * v / xmax
            b += [f'<line x1="{x:.1f}" y1="{top-4}" x2="{x:.1f}" y2="{bot}" stroke="{th["grid"]}"/>', t(x, bot + 20, f"{v:,}", th["sub"], 12, "middle")]
        for i, (lab, v, k) in enumerate(data):
            y = top + i * rh + 6; L = (x1 - x0) * v / xmax
            b += [t(x0 - 10, y + 14, lab, th["ink"], 13, "end"),
                  f'<path d="M{x0} {y}h{L-4:.1f}q4 0 4 4v12q0 4 -4 4h-{L-4:.1f}z" fill="{th["s"][k]}"/>', t(x0 + L + 8, y + 15, f"{v:,.0f}", th["ink"], 13, weight=600)]
        return "".join(b)
    save(name, w, h, title, sub + " " + "; ".join(f"{a}: {b:,.0f}" for a, b, _ in data), body)

def lines(name, title, sub, xlab, series, ticks, ymax, step, logx=True, nudge={}):
    w, h, x0, x1, y0, y1 = 860, 440, 70, 600, 380, 80
    lo, hi = math.log2(ticks[0]), math.log2(ticks[-1])
    X = lambda v: x0 + (x1 - x0) * (math.log2(v) - lo) / (hi - lo); Y = lambda v: y0 - (y0 - y1) * v / ymax
    def body(th):
        b = [t(24, 34, title, th["ink"], 18, weight=600), t(24, 56, sub, th["sub"])]
        for v in range(0, ymax + 1, step):
            b += [f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{th["grid"]}"/>', t(x0 - 10, Y(v) + 4, f"{v:,}", th["sub"], 12, "end")]
        for v in ticks: b.append(t(X(v), y0 + 20, f"{v//1024}K" if v >= 1024 else str(v), th["sub"], 12, "middle"))
        b.append(t((x0 + x1) / 2, y0 + 44, xlab, th["sub"], 12, "middle"))
        for i, sr in enumerate(series):   # None keeps a colour slot free, so a model keeps its colour across charts
            if not sr: continue
            lab, d = sr; pts = sorted(d.items()); c = th["s"][i]
            b.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + " ".join(f"{X(a):.1f},{Y(v):.1f}" for a, v in pts) + '"/>')
            b += [f'<circle cx="{X(a):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{c}" stroke="{th["bg"]}" stroke-width="2"/>' for a, v in pts]
            a, v = pts[-1]; ly = Y(v) + 4 + nudge.get(i, 0); tx = X(a) + 14
            b.append(t(tx, ly, f"{v:,.0f}", th["ink"], 13, weight=600)); b.append(t(tx + 8 * len(f"{v:,.0f}") + 6, ly, lab, th["sub"], 13))
        return "".join(b)
    save(name, w, h, title, sub + " " + "; ".join(lab + ": " + ", ".join(f"{a}={v:,.0f}" for a, v in sorted(d.items())) for lab, d in filter(None, series)), body)

llama27 = st.mean(r["pp_tps"] for r in json.load(open(N / "llamacpp_nospec.json", encoding="utf8"))["speed"] if 29000 < r["prompt_n"] < 34000)
vllm = next(r["prefill_tok_s"] for r in json.load(open(R / "data/vllm-mxfp4/vllm_ab_spec5_330w.json"))["rows"] if r["depth"] == 32000)
q_ll, q_ra, q_t2 = ladder(Q / "ladder_llamacpp_1205.jsonl"), ladder(Q / "ladder_radiance250_mtp2.jsonl"), ladder(Q / "ladder_tp2_mixed_pair_262k.jsonl")
m1, m2 = ladder2(T / "ladder_prod_step.jsonl"), ladder2(T / "ladder_tp2_1m.jsonl")
g1, g2 = ladder2(T / "ladder_qwen38_tp1.jsonl"), ladder2(T / "ladder_qwen38_tp2.jsonl")
K = 32768
bars("reading_speed", "Reading speed at about 32K tokens", "Prefill, tokens per second, one request, nothing cached. Higher is better.", [
    ("Qwen3.8-27B · llama.cpp", llama27, 0), ("Qwen3.8-27B · Radiance", g1[K], 0), ("Qwen3.8-27B · vLLM", vllm, 0), ("Mistral 5 Nano 95B · Radiance", m1[K], 0),
    ("Qwen4-35B-A3B · llama.cpp", q_ll[K], 0), ("Qwen4-35B-A3B · Radiance", q_ra[K], 0),
    ("Qwen3.8-27B · Radiance", g2[K], 1), ("Mistral 5 Nano 95B · Radiance", m2[K], 1), ("Qwen4-35B-A3B · Radiance", q_t2[K], 1)],
    ["one R9700", "two cards (Qwen4: R9700 + 9070 XT)"], 12000, 3000)
lines("reading_by_depth", "What a longer prompt does to reading speed", "Prefill, tokens per second, by prompt length. One R9700 unless marked.", "prompt length (tokens)", [
    ("Qwen4, Radiance", q_ra), ("Mistral 5 Nano, two cards", m2), ("Qwen3.8-27B, two cards", g2), ("Qwen4, llama.cpp", q_ll), ("Qwen3.8-27B, Radiance", g1)],
    [2048, 8192, 32768, 131072], 12000, 3000, nudge={2: -8, 3: 0, 4: 10})
lines("many_chats", "Writing speed with many chats at once", "All chats added together, tokens per second, short prompts, 512 forced tokens each.", "chats writing at the same time", [
    ("Qwen4, one card", conc(Q / "conc_ab26_r260_d2.jsonl")), ("Mistral 5 Nano, two cards", conc(T / "conc_mistral_tp2_1m_s32.jsonl")),
    ("Qwen3.8-27B, two cards", conc(T / "conc_qwen38_tp2.jsonl")), None, ("Mistral 5 Nano, one card", conc(T / "conc_mistral_tp1_1m_s32.jsonl"))], [1, 2, 4, 8, 16, 32], 1600, 400)
if __name__ == "__main__":
    print("llama27", llama27, "vllm", vllm); [print(n, {k: round(v) for k, v in d.items()}) for n, d in dict(q_ll=q_ll, q_ra=q_ra, q_t2=q_t2, m1=m1, m2=m2, g1=g1, g2=g2).items()]
