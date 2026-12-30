# 17 — Qwen4-35B-A3B on one R9700: over 10,000 tok/s of prefill, flat to 128K

> **Date:** 2026-12-04 to 2026-12-12. One R9700 at −120 mV / 330 W / MCLK 1359, 64 GB RAM, unless a row says otherwise.
> Radiance 2.5.0, 2.6.0 and 2.9.0, running an abliterated IQ4R-V4 build (davetha) with i8 KV; llama.cpp `a4e5552db`
> (Vulkan) running the stock UD-Q4_K_XL with q8_0 KV. Two runs per depth. §5 uses the R9700 + RX 9070 XT pair.

**Short version:** a 35B mixture-of-experts model with 3B active reads a 128K prompt at **10,468 tok/s** on one card
under Radiance, 4.2× llama.cpp, and writes 1,299 tok/s across 32 chats. It scored 17/19 on Core-19. The price was
stability: one Radiance version hung the card twice.

## 1. Speed by depth

tok/s, prefill / decode:

| Depth | llama.cpp, no draft | Radiance 2.5.0, no draft | Radiance 2.5.0, MTP depth 2 |
|---|---|---|---|
| 2K | 3,532 / 115 | 9,427 / 149 | 9,149 / 196 |
| 8K | 4,178 / 112 | 10,822 / 148 | 10,707 / 192 |
| 32K | 3,735 / 104 | 10,777 / 146 | 10,732 / 191 |
| 128K | 2,483 / 86 | 10,556 / 143 | 10,468 / 187 |

llama.cpp loses a third of its reading speed between 2K and 128K. Radiance loses nothing.

**Don't use MTP with this model on llama.cpp Vulkan** (`a4e5552db`): prefill collapsed to about 260 tok/s and decode
halved, even with 51–74% of drafts accepted.

**MTP depth 2 is the best on Radiance.** On 2.9.0, depth 2 / 3 / 4 decoded 204 / 182 / 167 tok/s on average over the
same four depths, and depth 2 stayed ahead under load (1,328 vs 1,193 tok/s at 32 chats for depths 2 and 3).

## 2. Many chats on one card

Short prompts, 512 forced tokens, temperature 0.7. Totals count only the time when every chat was writing.

| Chats | llama.cpp (`-np 4`) | Radiance 2.6.0, 32 slots | Radiance 2.6.0, 56 slots |
|---|---|---|---|
| 1 | 116 | 202 | – |
| 4 | 280 | 527 | – |
| 8 | queues | 742 | – |
| 16 | – | 1,002 | – |
| 32 | – | **1,299** | 1,354 |
| 48 | – | – | 1,635 |
| 56 | – | – | **1,765** |

At 56 chats each still gets 30–33 tok/s, and the slowest first word took 1.92 s. The total was still climbing. VRAM is
the limit: 64 slots would not load, because each slot pins about 120 MiB of linear-attention state. The 56-slot run used a
262,144 limit per chat; the 32-slot run used 524,288.

## 3. Tuning the card: undervolt for reading, memory clock for writing

Nine combinations of offset (−50 / −80 / −120 mV) and memory clock (1158 / 1258 / 1359 MHz), all at 330 W, each
setting read back from the driver.

- **Prefill is power-bound.** −50 → −120 mV gave Qwen4 +2.1% at 32K (3,469 → 3,542) and the 27B on Radiance +3.9%
  (2,824 → 2,933), at the same power, because the core clocks higher.
- **Decode is bandwidth-bound.** 1158 → 1359 MHz (+17%) gave Qwen4 +11.6%, and the 27B +15.4% without a drafter. The
  undervolt did nothing for decode.
- `-ub 1024` on llama.cpp gave +5% prefill at 8K and at 32K depth over the default 512.
- A faster fan on the neighbouring card changed nothing: every result within 0.7%.
- −120 mV is this card's result. A second R9700 made silent errors at the same offset ([docs/18 §5](18-two-r9700s.md)).

## 4. Radiance versions: check before you upgrade

| Version | What we measured |
|---|---|
| 2.5.0 | First with Qwen4 support. On the 27B it reads **2.8–4.7% slower** than 2.3.0 without a drafter; decode unchanged. |
| 2.6.0 | Same speed as 2.5.0 on Qwen4 (within 3%). Repeating a cached prompt gave a different answer in **7 and 15 of 20** cycles, for the two test prompts. |
| 2.9.0 | Same test: **0 and 2 of 20**. Speed unchanged. **Hung the card twice** under 8–16 chats in one day, though an earlier 32-chat run passed. |

The cache fault matters more than it looks. The wrong answers mostly read as normal text, so nothing crashes and
nothing is logged. [`repro_prefix_hit.py`](../scripts/radiance/repro_prefix_hit.py) tests for it. We chose the version
that hangs over the one that is silently wrong. The version used in docs/18 is 2.14.0; this test was not repeated there.

## 5. Splitting it across an R9700 and an RX 9070 XT works

Tensor parallel on this mixed pair crashed under vLLM ([docs/03](03-multi-gpu.md)). Radiance 2.6.0 runs it. Each card
can only use 16 GB, so slots drop to 16 at a 262,144 limit.

| | R9700 alone | R9700 + 9070 XT |
|---|---|---|
| Prefill at 32K / 128K | 10,569 / 10,306 | 11,519 / 11,208 |
| Decode at 32K / 128K | 200 / 188 | 314 / 304 |
| Total at 4 / 8 / 16 chats | 527 / 742 / 1,002 | 825 / 1,047 / 1,411 |

So a second card buys about 9% in reading and 57–61% in single-chat writing for a model that already fits on one.

## 6. Quality: 17/19 on Core-19 with 19 agents at once

All 19 tasks ran in parallel at `xhigh`, 2.5.0, MTP depth 2, 524,288 context. The whole run, retries included, took
**2 h 22 min**. `configure-git-webserver` and `extract-elf` failed both attempts. `mailman`, the 27B's unreliable task,
passed first time. It used 50.9M input and 1.66M output tokens in the first round, against 12.5M and 0.86M for the 27B
([docs/16 §7](16-radiance-27b-one-card.md)): it gets there by taking more steps. One run each, so one task of difference
is within chance.

## 7. What the 8-bit context costs

Everything above uses i8 KV. On 2026-12-05 it was compared with uncompressed bf16 KV on Radiance 2.5.0, on a development
build that also added experimental KV formats. Deterministic mode, 1,023 scored tokens at each of five depths from 4K to 256K:

| | bf16 | i8 |
|---|---|---|
| Mean KL from bf16 | ~10⁻¹⁰ (two bf16 runs) | **0.050** |
| Same top choice for the next token | 100% | 91.6% |
| Perplexity | 8.045 | 7.995 |
| Hidden facts found, 32K to 256K | 10 of 10 | 30 of 30 |
| Prefill / decode at 128K | 9,334 / 139 | 10,126 / 141 |

- KL doesn't grow steadily with depth: 0.030 at 4K and 0.019 at 256K. It was 0.168 at 128K, on a slice of a famous novel.
- With bf16 KV streamed from system RAM, one R9700 also answered 12 of 12 needle queries at depths up to 1,029,770 tokens.
  At about 1.03M the first word took about 421 s and decode ran at 40 tok/s.
- Recall of single facts is an easy test. It says little about reasoning over a long context.

## Raw data
Data: [data/radiance/qwen4-35b-a3b](../data/radiance/qwen4-35b-a3b), [data/radiance/core19](../data/radiance/core19).
Harnesses: [scripts/radiance](../scripts/radiance). The §7 figures come from that session's report; its raw logs are not published.
Measurement traps hit along the way: [MISTAKES.md](../MISTAKES.md).
