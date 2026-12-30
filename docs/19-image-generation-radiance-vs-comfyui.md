# 19 — Image generation: Radiance is 5–16% faster than ComfyUI, and far faster when you edit with new prompts

> **Date:** 2026-12-29. One R9700, warm runs. Radiance 2.14.0 vs ComfyUI master `cf82f2a` (PyTorch 2.15, ROCm 10.2).
> Models: Z-Image-Turbo, Qwen-Image 2.1 and Qwen-Image-2.1-Turbo, all with bf16 diffusion weights unless a row says otherwise.
> Quality was judged by eye on a few pairs, by one person.

**Short version:** at the same settings the two are close, with Radiance ahead by 5–16% on Turbo. The big gap is
editing with a prompt you haven't used before: 6.5 s against 53 s. An int8 diffusion model then cuts another third off
Radiance's time.

## 1. Same model, same steps

| Test | Radiance | ComfyUI |
|---|---|---|
| Z-Image-Turbo, 8 steps, 1024² | 4.08 s | 4.41 s |
| Qwen-Image 2.1, 25 steps, 1024² | 14.7–14.9 s | 15.05 s |
| Qwen-Image 2.1, 25 steps, 2048² | 81.9 s | 91.6 s |
| Qwen-Image-2.1-Turbo, 8 steps, 1024² | 4.95 s | 5.28 s |
| Qwen-Image-2.1-Turbo, 8 steps, 2048² | 26.8 s | 31.2 s |
| Turbo edit, 1 reference, repeated prompt | 6.43 s | 6.82 s |
| Turbo edit, 2 references, repeated prompt | 8.05 s | 8.43 s |
| **Turbo edit, 1 reference, new prompt** | **6.51 s** (n=1) | **53.3–53.5 s** |
| **Turbo edit, 2 references, new prompt** | **8.05 s** (n=1) | **101.4–101.7 s** |

ComfyUI caches the encoded prompt, so repeating one hides the wait. A faster community encode node cut the two edits to
30.2 s and 55.2 s. The GPU reads about 100% busy at only 70–75 W during the wait; the cause isn't diagnosed.

## 2. Smaller weights on Radiance (Turbo)

| Diffusion model + text encoder | File | 1024² | 2048² | Edit, 1 / 2 references | Full-size references that fit |
|---|---|---|---|---|---|
| bf16 + int8 | 24.3 GB | 4.95 s | 26.7 s | 6.5 / 8.05 s | 1 |
| bf16 + int4 | 20.9 GB | 4.93 s | 26.7 s | 6.55 / 8.19 s | 2–3 |
| **int8 + int8** | 17.3 GB | **3.25 s** | 19.0 s | 4.56 / 5.99 s | 4–5 |
| **int8 + int4** | 14.0 GB | 3.26 s | 19.0 s | 4.58 / 6.02 s | 5–6 |
| int4 + int4 | 10.6 GB | 3.62 s | 20.5 s | 5.03 / 6.53 s | 7 |

- **int8 is faster than int4** as well as closer to the original.
- Shrinking the text encoder costs no time, but it changes composition more than int8 diffusion weights do.
- Six references took 12.9 s (int8 + int4) and 13.6 s (int4 + int4). Counts not run as an edit are computed from the
  cache size. The hard limit works out at eight.

## 3. Two traps

- **Radiance's default config refuses every edit on one card.** Each reference takes about 4,100 cache rows and only
  4,064 were free. `max-num-seqs: 1` and a set `image-gen-max-refs` make room.
- **Don't edit an image with the seed that generated it.** The result comes out oversaturated.

ComfyUI is still the one with node graphs and ControlNet. Its memory settings are in [docs/09](09-comfyui-memory.md).

## Raw data
Data: [data/radiance/images](../data/radiance/images) (the Turbo timings; the Z-Image, Qwen-Image 2.1
base and new-prompt rows come from the session notes and have no published log).
Measurement traps hit along the way: [MISTAKES.md](../MISTAKES.md).
