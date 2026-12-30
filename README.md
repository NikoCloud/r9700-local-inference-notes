# Running big language models on a Radeon AI PRO R9700

[![hardware: R9700](https://img.shields.io/badge/hardware-1%E2%80%932%C3%97%20R9700%2032%20GB-ED1C24)](#the-machine)
[![engines: Radiance · llama.cpp · vLLM](https://img.shields.io/badge/engines-Radiance%20%C2%B7%20llama.cpp%20%C2%B7%20vLLM-555555)](#which-engine-to-run)
[![status: living notes](https://img.shields.io/badge/status-living%20notes-2EA44F)](FINDINGS.md)
[![license: CC BY 4.0 / MIT](https://img.shields.io/badge/license-CC%20BY%204.0%20%2F%20MIT-97CA00)](LICENSE)

*Field notes from one home machine. Last material update: **2026-12-29**.*

The R9700 is a 32 GB workstation card from AMD, and when we got one there was very little written down about running
language models on it. So we measured: three engines, about a dozen models, one card and then two. This page has the
results that would have saved us the most time. Every number links to the full write-up, with the raw data behind most of them.

Two words come up everywhere. **Reading** is how fast the model gets through your prompt (*prefill*), and it decides how
long you wait for the first word. **Writing** is how fast the answer comes out (*decode*). Both are in tokens per second.

## The short answers

| Question | Answer |
|---|---|
| Can one card run a good model well? | Yes. Qwen3.8-27B with its full 262K context reads at about 3,000 tok/s and writes code at about 180. [Details](#one-card-three-models) |
| Which engine? | Radiance for speed. llama.cpp for ease and the widest choice of models. [Details](#which-engine-to-run) |
| What was fastest on one card? | Qwen4-35B-A3B on Radiance: over 10,000 tok/s reading, even on a 128K prompt. [Details](#one-card-three-models) |
| How many people or agents can share a card? | 32 chats at about 40 tok/s each with Qwen4. [Details](#many-chats-at-once) |
| Is a second card worth it? | For a model that doesn't fit on one, very much: 2× to 4.5× the speed. For one that does, you mostly gain context. [Details](#what-a-second-card-buys) |
| Can I undervolt it? | Yes, but test each card. One of ours gave wrong results without ever crashing. [Details](#power-heat-and-undervolting) |
| Is it good for images? | Yes: 3.3 to 5 seconds for a 1024×1024 image with Qwen-Image Turbo. [Details](#making-images) |

**On this page:** [The machine](#the-machine) · [Which engine](#which-engine-to-run) · [One card](#one-card-three-models) ·
[Many chats](#many-chats-at-once) · [Two cards](#what-a-second-card-buys) · [Drafting](#writing-faster-with-a-drafter) ·
[Power](#power-heat-and-undervolting) · [Images](#making-images) · [Quality](#does-the-quality-hold-up) ·
[Mistakes](#what-fooled-us) · [Still broken](#what-still-doesnt-work) · [The rest of the repo](#the-rest-of-the-repo)

---

## The machine

It changed along the way, so check the date on a result before comparing it with yours.

| | Until late 2026 | Since December 2026 |
|---|---|---|
| Graphics | R9700 32 GB + RX 9070 XT 16 GB | Two R9700 32 GB (from 12-29) |
| Memory | 32 GB DDR4 | 64 GB DDR4 (from 12-04) |
| Power supply | 1000 W | 1200 W |

The rest stayed put: Ryzen 9 5900X, an X570 board giving each card PCIe 4.0 x8, and CachyOS (Arch Linux). Results from
early September ran at a 250 W limit per card, and most since then at 330 W. More in [docs/01](docs/01-hardware-and-software.md).

## Which engine to run

This is the choice that matters most. The same card and the same prompt can be nearly three times slower on the wrong engine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/radiance/charts/reading_speed-dark.svg">
  <img alt="Bar chart of reading speed at about 32K tokens. One R9700: Qwen3.8-27B reads 1,129 tok/s on llama.cpp, 3,005 on Radiance and 3,238 on vLLM; Mistral 5 Nano 3,592; Qwen4 3,735 on llama.cpp and 10,732 on Radiance. Two cards: 4,140, 9,803 and 11,519." src="data/radiance/charts/reading_speed-light.svg">
</picture>

*Drafters were on in some of these runs, which doesn't affect reading. Dates run from September (vLLM) to December.*

| Engine | Pick it for | Watch out for |
|---|---|---|
| [Radiance](https://hub.docker.com/r/stilldeadcode/radiance) | The best mix of speed, context and many chats on this card | Only runs its own `.rad` files, and updates can break things. Test before you upgrade |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (Vulkan) | Easy setup, almost any model, full context on one card | Slows down on long prompts and doesn't scale past a few chats |
| [vLLM](https://github.com/vllm-project/vllm) (ROCm) | Lots of short jobs on a small model | Slow until you change three defaults, and context is tight on one card |

If you use vLLM, set all three: `--attention-backend TRITON_ATTN`, prefix caching on, and CUDA graphs left on. That took
it from 10 to 32 tok/s at 35K tokens. With llama.cpp, Vulkan beat ROCm on long prompts (857 vs 675 tok/s at 39K), while
ROCm won on very short ones.

*Full write-ups: [Radiance vs llama.cpp](docs/16-radiance-27b-one-card.md) · [llama.cpp vs vLLM](docs/02-engines-llamacpp-vs-vllm.md) ·
[vLLM with 4-bit fp8 weights](docs/13-vllm-mxfp4-w4a8-rdna4.md) · [ROCm vs Vulkan](docs/05-rocm-vs-vulkan.md)*

## One card, three models

| On one R9700, with Radiance | Qwen3.8-27B | Qwen4-35B-A3B | Mistral 5 Nano 95B |
|---|---|---|---|
| Fits in the card's memory? | Yes | Yes, with a lookup table in system RAM | No, up to 38 GiB sits in system RAM |
| Reading at 8K / 32K / 128K | 3,431 / 3,005 / 1,976 | 10,707 / 10,732 / 10,468 | 2,942 / 3,592 / 3,627 |
| Writing, one chat | 74 | 202 | 96 |
| Writing, four chats together | 244 | 527 | 201 |
| Longest chat we configured | 262K | 512K | 1M |
| Core-19 score | 18/19 | 17/19 | not tested |

*Writing is a story prompt with a drafter on; code goes faster ([below](#writing-faster-with-a-drafter)). Radiance 2.14.0,
2.5.0/2.6.0 and 2.12.0/2.14.0, December 2026.*

Speed at the start of a chat tells you little. What counts is what happens once the context is full:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/radiance/charts/reading_by_depth-dark.svg">
  <img alt="Line chart of reading speed from 2K to 128K tokens. Qwen4 on Radiance stays above 10,000 tok/s to 128K. Mistral 5 Nano on two cards goes from 9,535 to 9,210, Qwen3.8-27B on two cards from 4,450 to 3,102, Qwen4 on llama.cpp from 3,532 to 2,483, and Qwen3.8-27B on one card from 3,434 to 1,976." src="data/radiance/charts/reading_by_depth-light.svg">
</picture>

For a chat that keeps going, caching matters more than any of this. The right settings cut a follow-up message on Radiance
from 1.07 s of re-reading to under 0.1 s, and a new chat on llama.cpp from 16.5 s to 0.9 s.

> **Settings worth copying (Radiance with a DFlash2 drafter):** `prefix-resume: nearest` and
> `checkpoint-draft-window: true`. You need both. [Why](docs/16-radiance-27b-one-card.md)

*Full write-ups: [Qwen3.8-27B](docs/16-radiance-27b-one-card.md) · [Qwen4-35B-A3B](docs/17-qwen4-35b-a3b.md) ·
[Mistral 5 Nano](docs/18-two-r9700s.md)*

## Many chats at once

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="data/radiance/charts/many_chats-dark.svg">
  <img alt="Line chart of total writing speed from 1 to 32 chats. Mistral 5 Nano on two cards reaches 1,577 tok/s at 32 chats, Qwen4 on one card 1,299, Mistral 5 Nano on one card 354. Qwen3.8-27B on two cards reaches 468 at 8 chats, its slot limit in that run." src="data/radiance/charts/many_chats-light.svg">
</picture>

- **Qwen4 on one card** gives 32 chats about 40 tok/s each. With 56 chats it reached 1,765 tok/s in total and was still
  climbing; memory ran out first.
- **A small model goes further still.** A 9B on the 16 GB RX 9070 XT wrote 1,915 tok/s for 60 agents under vLLM, and
  described 134 images in 31.7 seconds.
- **Turn the drafter off for big crowds on vLLM.** It helped one chat by 34% and halved the total at 60.
- **Test with full chats.** These prompts were short. With 512K tokens spread over 16 chats, Mistral on one card fell to
  176 tok/s in total and took almost eight minutes to read everything. Two cards did it in one minute.

*Full write-ups: [Qwen4](docs/17-qwen4-35b-a3b.md) · [Mistral and Qwen3.8](docs/18-two-r9700s.md) · [60 agents on a 9B](docs/14-vllm-9b-mxfp4-60-agent-fanout.md)*

## What a second card buys

It depends on whether the model already fits on one.

| One card → two cards | Mistral 5 Nano 95B (doesn't fit) | Qwen3.8-27B (fits) |
|---|---|---|
| Reading at 32K | 3,592 → 9,803 (**2.7×**) | 3,005 → 4,140 (1.4×) |
| Writing, one chat | 96 → 191 (2.0×) | 74 → 112 (1.5×) |
| Writing, most chats tested on both | 354 → 1,577 at 32 chats (**4.5×**) | 244 → 345 at 4 chats (1.4×) |
| Context shared by all chats | 1.69M → 1.36M tokens | 419K → 1.32M tokens (**3.1×**) |

*Mistral's shared context goes down, most likely because two cards spend that memory on keeping the model in VRAM.*

- **Very long prompts work.** On two cards, Mistral read 971,577 tokens in just over three minutes and found all three codes we
  had hidden in it.
- **The cards don't have to match, if the engine copes.** Radiance split Qwen4 across the R9700 and the RX 9070 XT and wrote
  57% faster. vLLM crashed on the same pair.
- **With llama.cpp, a second card added room but no speed** in our tests.

*Full write-ups: [two R9700s](docs/18-two-r9700s.md) · [the mixed pair](docs/03-multi-gpu.md)*

## Writing faster with a drafter

A drafter guesses the next few words and the model checks them in one go. The model still has the last word, and the gain
depends almost entirely on what you're writing. Qwen3.8-27B on one card:

| Setup | Code | Editing code | Prose |
|---|---|---|---|
| Radiance, no drafter | 44 | 44 | 44 |
| **Radiance, DFlash2 depth 7 + hybrid** | **183** | **237** | **83** |
| llama.cpp, no drafter | – | 35 | 35 |
| llama.cpp, MTP | – | 77 | 57 |
| **llama.cpp, n-gram lookup then MTP** | – | **123** | **57** |

*Tok/s, one chat, temperature 0. The Radiance rows are from November and the llama.cpp rows from September, with different prompts,
so compare within an engine.*

- On llama.cpp use `--spec-type ngram-mod,draft-mtp`. It was never slower than MTP alone and needs no extra memory.
- Check that your drafter is really on. Ours was off for a whole session because llama.cpp's default is off.
- Don't use MTP with Qwen4 on llama.cpp's Vulkan backend. Reading dropped to about 260 tok/s.

*Full write-ups: [MTP and DFlash2](docs/04-speculative-decoding.md) · [n-gram lookup](docs/12-prompt-lookup-decoding.md) · [Radiance settings](docs/16-radiance-27b-one-card.md)*

## Power, heat and undervolting

| Change | Reading | Writing |
|---|---|---|
| Power limit 250 → 330 W (vLLM, 27B) | +13 to +15% | +7% |
| Undervolt −50 → −120 mV, still 330 W | +2 to +4% | no change |
| Memory clock 1158 → 1359 MHz | under 3% either way | +10 to +15% |

Reading is limited by power and writing by memory speed, so tune for whichever you wait on.

> **Test an undervolt by its output.** At −120 mV our second R9700 passed for stable: no crash and a clean log. But the
> same image with the same seed came out different 6 times in 24. At −90 mV it was right 30 times out of 30. The
> first card is fine at −120 mV.

- **Heat:** two cards side by side reached 106 and 108 °C at the hot spot under long loads. The limit is 110 °C.
- **Power supply:** two R9700s peaked at 798 W together. That is a once-a-second reading. Short spikes go much higher: we
  caught 488 W from a single R9700 capped at 250 W.

*Full write-ups: [power and stability](docs/06-power-and-stability.md) · [tuning grid](docs/17-qwen4-35b-a3b.md) · [the undervolt test](docs/18-two-r9700s.md)*

## Making images

Seconds per image on one R9700, once the model is loaded:

| Qwen-Image-2.1-Turbo | Radiance | ComfyUI |
|---|---|---|
| 1024 × 1024 | 4.95 | 5.28 |
| 2048 × 2048 | 26.8 | 31.2 |
| Edit with one reference, prompt used before | 6.4 | 6.8 |
| **Edit with one reference, new prompt** | **6.5** | **53** |
| 1024 × 1024 with an int8 model | **3.25** | not tested |

ComfyUI is still the one to use for node graphs and ControlNet. On a machine with 32 GB of RAM, start it with
`--cache-ram 2 4`: that took one of our workflows from 98–229 seconds an image to 25–28.

*Full write-ups: [Radiance vs ComfyUI](docs/19-image-generation-radiance-vs-comfyui.md) · [ComfyUI memory](docs/09-comfyui-memory.md)*

## Does the quality hold up?

We use [Core-19](https://github.com/kyuz0/terminal-bench-mini): 19 real terminal jobs, such as fixing a broken build or
setting up a server, each checked by a script. Every model here is a 4-bit version.

| Model and setup | Solved | Time | Agents at once |
|---|---|---|---|
| Qwen3.8-27B abliterated, Radiance | **18/19** | 2 h 09 min | 4 |
| Qwen3.8-27B heretic, vLLM MXFP4 | **18/19** | 4 h 14 min | 1 |
| Qwen4-35B-A3B abliterated, Radiance | 17/19 | 2 h 22 min | 19 |
| Qwen3.8-27B heretic, llama.cpp | 17/19 | 7 h 13 min | 1 |
| Qwen3.8-27B stock, vLLM MXFP4 | 17/19 | 7 h 52 min | 1 |
| Qwen3.8-27B Turbo fine-tune, llama.cpp | 9 of the 14 it could run | – | 1 |
| MiniCPM5-2B, on a laptop | 2/19 | – | 2 |

*Up to two attempts per task. Times are wall clock for the Radiance runs and summed agent time for the one-at-a-time runs.
"Heretic" and "abliterated" are versions with refusals removed.*

One task more or less is chance, so read the top five as a tie. The useful lesson is about the faster Turbo model: in
four of its five real failures it announced success on work it hadn't properly checked.

*Full write-ups: [Core-19](docs/08-agentic-benchmark-core19.md) · [what the reasoning shows](docs/11-reasoning-traces-and-sanity-checks.md) · [picking a model](docs/07-model-qualification.md)*

## What fooled us

We were confidently wrong a lot. These are the ones most likely to catch you too:

1. **A speed that was really the cache.** We "measured" 37,931 tok/s of reading because the prompt had been seen before. Start
   every test prompt with something random.
2. **Short tests that picked the wrong winner.** ROCm beats Vulkan by 27% on a tiny prompt and loses on a long one. Test at
   the length you'll use.
3. **A cache that quietly changed the answers.** With one Radiance version, repeating a cached prompt changed the answer in up
   to 15 of 20 tries. Nothing crashed. [This script](scripts/radiance/repro_prefix_hit.py) checks for it.
4. **A "slow engine" that was our own settings.** vLLM looked three times slower than it is until we changed its defaults.
5. **The agent software.** 69% of one 40,000-token prompt was tool descriptions, and a hidden background request ran after every
   turn. Look there before tuning the engine. [More](docs/10-agent-harness-lessons.md)

The full list, with how each was caught, is in **[MISTAKES.md](MISTAKES.md)**.

## What still doesn't work

- **Radiance can hang the card.** Version 2.9.0 did it twice in a day under load. 2.14.0 hasn't so far, but we haven't soaked it.
- **vLLM can't split a model across an R9700 and an RX 9070 XT.** It crashes in a math kernel.
- **A compressed context isn't quite free, and we've only checked one model.** On Qwen4, storing it in 8 bits still found every
  hidden fact up to 256K tokens, but the model's top choice for the next word changed about 8% of the time.
  [Details](docs/17-qwen4-35b-a3b.md). Qwen3.8 and Mistral are untested.

The whole list, with next steps: **[OPEN-PROBLEMS.md](OPEN-PROBLEMS.md)**.

---

## The rest of the repo

| | |
|---|---|
| [docs/](docs/README.md) | 19 dated write-ups, one per topic |
| [LEVERS.md](LEVERS.md) | every setting we changed, and what it did |
| [FINDINGS.md](FINDINGS.md) | every discovery, newest first |
| [MISTAKES.md](MISTAKES.md) | what we got wrong, and how we found out |
| [OPEN-PROBLEMS.md](OPEN-PROBLEMS.md) | what's broken, unexplained or untested |
| [METHODOLOGY.md](METHODOLOGY.md) | 47 rules for measuring, each from an incident |
| [scripts/](scripts/README.md) · [data/](data/README.md) · [patches/](patches/README.md) | the test scripts, raw results and llama.cpp patches |
| [CLAUDE.md](CLAUDE.md) | how this repo is kept up to date |

## How to read the numbers

- **This is one machine, and most cells are a single run.** Where we repeated a run on the same build, the spread was usually
  around 1%. Treat small differences as ties.
- **Results belong to their date.** Software for this card changes weekly, so re-check anything you plan to rely on.
- **Totals for many chats** count only the time when every chat was writing, unless a write-up says otherwise.
- **How it was made:** the owner measured and wrote this with AI coding assistants and local agents. Several of the mistakes
  were the assistants', and they are labelled that way.

## Credits

Almost nothing here is original work. The measurements are ours; the things measured are other
people's, and several of them are the only reason a result exists at all.

**Every vLLM number in these notes traces back to one chain of work.** It is not a small debt:

- **[z-lab](https://huggingface.co/z-lab)** — **ParoQuant** ([arXiv 2511.10645](https://arxiv.org/abs/2511.10645),
  ICLR 2026), the reference implementation, and the **trained Givens rotations** in
  [z-lab/Qwen3.8-27B-PARO](https://huggingface.co/z-lab/Qwen3.8-27B-PARO). Those rotations are load-bearing:
  training our own on this box left angles at *exactly zero* past layer ~10, so every rotated checkpoint
  here reuses theirs unchanged.
- **[Launch80](https://huggingface.co/Launch80)** — [Qwen3.8-27B-PARO-MXFP4](https://huggingface.co/Launch80/Qwen3.8-27B-PARO-MXFP4),
  the checkpoint that showed MXFP4 W4A8 on RDNA4 was real. It is the reference every vLLM figure in
  [13](docs/13-vllm-mxfp4-w4a8-rdna4.md) is measured against, and the format we rebuilt a heretic model into.
  **This one deserves spelling out.** RDNA4's fp8 path here was not unexplored — it was *tried and
  abandoned*. We could reach the `wmma_*_fp8_*` instructions and never get throughput out of them; a whole
  engine project was built against that wall and still came up short, and the working conclusion was that you
  needed an Instinct part. That card is the evidence that made us go back to something already written off —
  and the second attempt reached **225 TF/s**. Reviving a discarded line of work is worth more than pointing
  at a new one.
- **[ggz14](https://codeberg.org/ggz14/radiance-vllm-mxfp4)** — the hand-written HIP **fp8-WMMA kernels**, the
  ROCm path for the rotation extension, the vLLM quantization plugin, and `build_hybrid.py` (which rebuilt a
  27B into this format in 62 s). This is the work that made RDNA4's fp8 tensors usable at all; the gate was
  never the silicon.
- **[StillDeadcode](https://codeberg.org/StillDeadcode/vllm-radiance)** — `vllm-radiance`, the container
  image the whole stack runs inside.
- **[tcclaviger](https://huggingface.co/tcclaviger/Qwen3.8-27B-DFlash2-FP8)** — the DFlash2-FP8 drafter, the
  only speculative path these checkpoints have.

**The results from November on rest on another set of people:**

- **[StillDeadcode](https://hub.docker.com/r/stilldeadcode/radiance)** — Radiance itself, the engine behind most of the front
  page, and its official model files.
- **davetha** (the calibrated Qwen4 IQ4R-V4 builds), **longchps** (the Qwen3.8-27B IQ4R build), and **orcarouter** and
  **OpenUncensored** (the abliterated weights under them).
- **Mistral**, **Qwen** and the Z-Image team for the models, and **ComfyUI** for the image baseline.

**Also:**

- **kyuz0 (Donato)** for the AMD R9700 toolboxes and
  [terminal-bench-mini](https://github.com/kyuz0/terminal-bench-mini) (Core-19) — the benchmark and the
  reference results most of this repo is calibrated against.
- **[p-e-w](https://github.com/p-e-w/heretic)** for Heretic, and **timrohrbaugh** for the ARA fork and
  [Qwen3.8-27B-heretic-ara](https://huggingface.co/trohrbaugh/Qwen3.8-27B-heretic-ara) — KL 0.0535 from stock
  at 0/100 refusals, which is why stock-trained rotations transfer to it cleanly.
- Model and quant authors: **DavidAU** (Turbo Fable Cold-Fusion, NEO-CODE), **outsourc-e** (Unleashed),
  **mradermacher** (imatrix GGUFs), **Unsloth**, and the **Qwen** team.
- The llama.cpp, vLLM, ROCm, Mesa and ComfyUI projects.

## License

Documentation: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Scripts and patches: MIT. See [LICENSE](LICENSE).
