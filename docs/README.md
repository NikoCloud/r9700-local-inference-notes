# The docs

Nineteen dated write-ups **in the order they were written** — the numbering is chronological, not a
reading order. [LEVERS.md](../LEVERS.md) has the knob-by-knob deltas, [FINDINGS.md](../FINDINGS.md) the
one-line-per-discovery ledger, [MISTAKES.md](../MISTAKES.md) the corrections.

**By goal**

| Goal | Docs |
|---|---|
| The machine and its traps | [01](01-hardware-and-software.md) |
| Engine and backend choice | [16](16-radiance-27b-one-card.md), [17](17-qwen4-35b-a3b.md), [02](02-engines-llamacpp-vs-vllm.md), [05](05-rocm-vs-vulkan.md), [13](13-vllm-mxfp4-w4a8-rdna4.md) |
| Two GPUs | [18](18-two-r9700s.md), [03](03-multi-gpu.md) |
| Speculative decoding | [04](04-speculative-decoding.md), [12](12-prompt-lookup-decoding.md), [14](14-vllm-9b-mxfp4-60-agent-fanout.md) |
| Power and stability | [06](06-power-and-stability.md), [17 §3](17-qwen4-35b-a3b.md), [18 §5](18-two-r9700s.md) |
| Image generation | [19](19-image-generation-radiance-vs-comfyui.md), [09](09-comfyui-memory.md) |
| Models and quality | [07](07-model-qualification.md), [08](08-agentic-benchmark-core19.md), [11](11-reasoning-traces-and-sanity-checks.md) |
| Many agents on one card / vision at scale | [14](14-vllm-9b-mxfp4-60-agent-fanout.md) |
| Neighbours on the same box | [09](09-comfyui-memory.md), [10](10-agent-harness-lessons.md) |

**All docs**

| # | What's in it |
|---|---|
| [01](01-hardware-and-software.md) | Hardware and software stack: the two cards, host, drivers, and the traps specific to them |
| [02](02-engines-llamacpp-vs-vllm.md) | Engines — llama.cpp vs vLLM: configuration knobs and what actually made things faster |
| [03](03-multi-gpu.md) | Multi-GPU: layer/row/tensor splits, PP=2, TP=2, the mixed-SKU failure |
| [04](04-speculative-decoding.md) | Speculative decoding: MTP vs DFlash2, n_max sweeps, content-type effect, concurrency |
| [05](05-rocm-vs-vulkan.md) | ROCm vs Vulkan: backend comparison and the 16k cliff |
| [06](06-power-and-stability.md) | Power and stability: hard power-offs, transients, caps — what was and wasn't the cause |
| [07](07-model-qualification.md) | Model qualification: the four-model speed qualification (PP, TG, batching, MTP, VRAM) |
| [08](08-agentic-benchmark-core19.md) | Agentic quality A/B (Core-19): results, the setup-error outage, failure analysis |
| [09](09-comfyui-memory.md) | ComfyUI on the 16 GB card: RAM, eviction, quantised text encoders |
| [10](10-agent-harness-lessons.md) | What the agent framework did to the inference server, and reasoning-trace replay |
| [11](11-reasoning-traces-and-sanity-checks.md) | Sanity checks, a reasoning-loop A/B, and what the traces show |
| [12](12-prompt-lookup-decoding.md) | Prompt-lookup (n-gram) decoding, chaining it in front of MTP, the production switch |
| [13](13-vllm-mxfp4-w4a8-rdna4.md) | MXFP4 W4A8 on RDNA4's fp8 WMMA via vLLM: kernels, KV budgets, depth, concurrency, hard limits |
| [14](14-vllm-9b-mxfp4-60-agent-fanout.md) | A 9B on the 16 GB card for 60-agent fan-out: the drafter doubles makespan at n=60 (no-spec 2.22×, 2.4× pool), the chunk cliff, TDP is not a lever, and 134 vision tasks in 31.7 s |
| [15](15-turboquant-kv-quant-gfx1201.md) | TurboQuant KV quantization on gfx1201: four bugs before the crash (a disabled flash-attn path, not the rotation quant), the split-count lever, and R4D's fp8 edge isn't in the attention kernel |
| [16](16-radiance-27b-one-card.md) | Radiance vs llama.cpp for a 27B on one R9700: 2.6× the prefill, full 262K context, four agents, 18/19 on Core-19 |
| [17](17-qwen4-35b-a3b.md) | Qwen4-35B-A3B on one card: 10,000+ tok/s prefill flat to 128K, 32–56 chats, undervolt vs memory clock, engine-version faults, TP=2 on the mixed pair |
| [18](18-two-r9700s.md) | Two R9700s: Mistral 5 Nano 95B and Qwen3.8-27B on one card vs two, to 1M context; the silent undervolt errors; heat |
| [19](19-image-generation-radiance-vs-comfyui.md) | Radiance vs ComfyUI for Z-Image and Qwen-Image, and what smaller weights buy |

---

**Writing a new doc?** Start from [_TEMPLATE.md](_TEMPLATE.md). The update checklist is in
[../CLAUDE.md](../CLAUDE.md).
