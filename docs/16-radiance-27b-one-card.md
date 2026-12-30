# 16 — Radiance runs a 27B on one R9700 at 2.6× llama.cpp's reading speed, with the full 262K context

> **Date:** 2026-11-13 (§1) and 2026-11-28 (the rest). One R9700 at 330 W, desktop session running, 32 GB RAM.
> Radiance 2.3.0 (HIP container) vs llama.cpp `9183a552` (Vulkan). Model: Qwen3.8-27B. Radiance ran it as IQ4R, both
> stock and an abliterated build (orcarouter weights, longchps conversion); llama.cpp ran the heretic Q4_K_S. Same
> harness for both engines; two runs per depth. The 27B weights differ between engines, so this compares setups you
> can download, not one file on two engines.

**Short version:** [Radiance](https://hub.docker.com/r/stilldeadcode/radiance) is a C++/HIP engine written for RDNA4. On
one card it reads 2.6× faster than llama.cpp and writes 1.1–1.2× faster before any drafter. It also batches four agents
and still allocates 262,144 tokens per chat. That removes the trade-off [docs/13](13-vllm-mxfp4-w4a8-rdna4.md) ended
on, where vLLM had the speed and llama.cpp had the context.

## 1. The baseline moved first: llama.cpp `434ddbb` → `9183a552` (2026-11-13)

| Depth | Prefill before → after | Change |
|---|---|---|
| 8K | 1,092 → 1,150 tok/s | +5.3% |
| 15K | 1,057 → 1,116 | +5.6% |
| 30K | 973 → 1,023 | +5.2% |
| 150K | 585 → 600 | +2.5% |

The bigger gain was a cache fix. Qwen3.8 is a hybrid model, so llama.cpp can only resume a prompt from a saved
checkpoint, and with two checkpoints the one at the end of the shared system prompt was evicted first.
[`pin-first-checkpoint-9183a552.patch`](../patches/pin-first-checkpoint-9183a552.patch) keeps it. A new conversation with
the same system prompt went from **17,272 tokens in 16.5 s to 519 tokens in 0.9 s**.

## 2. No drafter: what each engine does on its own

| Depth | Prefill: Radiance stock | Prefill: Radiance abliterated | Prefill: llama.cpp | Decode: stock / abliterated / llama.cpp |
|---|---|---|---|---|
| 8K | 3,224 | 3,308 | 1,263 | 43.4 / 40.6 / 36.4 |
| 15K | 3,058 | 3,120 | 1,223 | 42.6 / 39.7 / 35.8 |
| 30K | 2,852 | 2,875 | 1,129 | 41.3 / 38.7 / 34.5 |
| 150K | 1,785 | 1,788 | 678 | 33.0 / 31.4 / 27.3 |

For scale, vLLM with MXFP4 read a 32K prompt at 3,238 tok/s on the same card in September ([docs/13](13-vllm-mxfp4-w4a8-rdna4.md)).
Radiance's advantage over that stack is context, not reading speed.

## 3. With DFlash2, code decodes at about 4× the plain speed

Stock IQ4R, tok/s at temperature 0 / 0.75 / 1:

| Config | Code | Code edit | Prose | 30K summary |
|---|---|---|---|---|
| no draft | 44 / 44 / 44 | 44 / 43 / 43 | 44 / 44 / 44 | 41 / 41 / 41 |
| depth 3 | 128 / 124 / 116 | 132 / 131 / 131 | 75 / 75 / 73 | 94 / 86 / 73 |
| depth 7 | 182 / 178 / 170 | 198 / 195 / 196 | 89 / 79 / 76 | 101 / 88 / 81 |
| **depth 7 + `draft-hybrid`** | 183 / 184 / 170 | **237 / 236 / 232** | 83 / 80 / 75 | 100 / 86 / 76 |

- The depth must be 1, 3 or 7. Depths 2, 4 and 5 refuse to start.
- The drafter was trained on stock Qwen. On the abliterated weights it lost 4–7%: code 175, edit 226, prose 79,
  summary 93 at temperature 0.
- `draft-min-accept 2.0` drops prose to the no-draft speed (44).

## 4. Four agents at once

Each stream holds 32K of history, sends 2K more and writes 256 tokens. Cells are tok/s per stream / all streams; the
total includes the reading time.

| Streams | Radiance, no draft | Radiance, DFlash2 depth 7 + hybrid | llama.cpp, no draft |
|---|---|---|---|
| 1 | 41 / 36 | 123 / 86 | 34 / 26 |
| 2 | 35 / 47 | 109 / 91 | 27 / 35 |
| 4 | 30 / 66 | 90 / 106 | not run (`-np 2`) |

## 5. The setting that matters most: `checkpoint-draft-window`

Out of the box, every follow-up message re-read about 2,900 tokens. The drafter's 2,048-token window made each cache
hit step back that far. `prefix-resume: nearest` **plus** `checkpoint-draft-window: true` fixes it; neither is enough
alone when a drafter is loaded.

| Request (17.3K shared prompt) | Radiance default | Radiance tuned | llama.cpp + pin |
|---|---|---|---|
| Continue a chat | 2,959 tokens, 1.07 s | 41–79 tokens, 0.05–0.1 s | 23 tokens, 0.25 s |
| New chat, same system prompt | 2,936 tokens, 1.05 s | 52–56 tokens, 0.05 s | 519 tokens, 0.75 s |

## 6. Memory

IQ4R weights take 14.4 GiB. With i8 KV that leaves a shared pool of **476,864 tokens** without a drafter and about
402,000 with DFlash2. Radiance claims the whole card by design, so a 98% VRAM reading is the pool, not a problem.

## 7. Quality: 18/19 on Core-19 in 2 h 09 min

Four agents in parallel, `xhigh` reasoning, 262,144 context, two attempts per task. The first round passed 17;
`mailman` passed on its retry and `extract-elf` failed twice. 95.7% of input tokens came from the prefix cache.
That matches the best 27B result here (18/19, heretic MXFP4 on vLLM). The llama.cpp run took 7 h 13 min of agent time, retries included, for 17/19, but one
task at a time, so the two wall clocks are not a like-for-like speed comparison.

On ten borderline-but-legitimate prompts the abliterated build refused 0 and the stock build 6 (keyword check, one run).

## Raw data
Data: [data/radiance/27b-one-card](../data/radiance/27b-one-card), [data/radiance/core19](../data/radiance/core19).
Harnesses: [scripts/radiance](../scripts/radiance). The §5 probe and the refusal prompts are not published.
Measurement traps hit along the way: [MISTAKES.md](../MISTAKES.md).
