# Profiles

`tools/profile_engine.py` runs the engine in-process, with no server, in three parts:

- **A. Stages in isolation.** Each graphed stage (backbone, cb0 sampler, depth decoder, Mimi) replayed at B = 1, 64, 128 and 224.
- **B. Live loop.** 224 requests always in flight on the given text set, with CUDA events around every stage of every tick. Per tick it reports:
    - wall time and GPU busy time;
    - GPU idle time (wall − busy, i.e. the host working while the GPU waits);
    - host phases.
- **C. Kernel census.** The eager bodies at B = 224, counted per kernel.

The live loop drives the engine directly, so its TTFA has no WebSocket hop. Do not compare it with server TTFA.

## Per tick at 224 seats (ms, live loop means)

| | A100 stock | A100 + depth_attn + pipeline | A100 all patches (v2, approx.) | H100 stock | H100 + depth_attn + mimi_fp16 |
|---|---:|---:|---:|---:|---:|
| file | a100/03 | a100/07 | a100/12 | h100/02 | h100/03 |
| depth decoder | 36.1 | 20.2 | 18.9 | 18.9 | **9.9** |
| Mimi decoder | 14.4 | 14.0 | 7.0 | 8.1 | 7.6 |
| backbone (decode + inline prefill) | 13.6 | 13.9 | 10.6 | 6.1 | 6.1 |
| cb0 sampler | 1.3 | 1.9 | 0.5 | 1.1 | 1.5 |
| **GPU busy** | **65.3** | **50.1** | **37.0** | **34.2** | **25.1** |
| **GPU idle (host work)** | 11.2 | 14.2 | 24.5 | 10.4 | 13.7 |
| **tick wall** | **76.5** | **64.4** | **61.5** | **44.6** | **38.9** |

"All patches v2" is depth_attn, pipeline, planner, mimi_fp16, bb_attn and depth_topk. Two caveats on that column:

- An early profiler bug warmed the engine twice, so treat it as approximate (fixed since).
- It shows the current bottleneck: GPU work has fallen to 37 ms, while host-side request planning (~10 ms per request under load) leaves the GPU idle 24 ms per tick.

## Kernel census (one frame at B = 224)

| GPU / config | depth kernels | depth ms | backbone ms | Mimi ms |
|---|---:|---:|---:|---:|
| A100 stock | 1,292 | 36.3 | ~10 | ~14 |
| A100 depth_attn | 1,292 | 20.9 | 9.8 | 14.4 |
| A100 + mimi_fp16 + bb_attn | 1,292 | 21.3 | 8.5 | 7.6 |
| A100 + depth_topk | 1,292 | 19.6 | 8.2 | 7.5 |
| H100 stock | 1,292 | 18.9 | 5.1 | 8.2 |
| H100 depth_attn + mimi_fp16 | 1,292 | 9.9 | 5.1 | 7.7 |

Where the time goes in each stage on A100, from the kernel census:

- **Depth decoder, stock.** FlashAttention 17.5 ms (124 calls; 128x128 tiles on sequences of 2-32 positions), GEMMs ~12 ms, top-k sampling 2.0, add+LayerNorm 1.4, GELU and other elementwise 2.1.
- **Depth decoder, with depth_attn.** GEMMs ~11 ms (~165 TFLOPS, about half of A100 peak), our attention 2.4, top-k 2.0 (1.2 with depth_topk), add+LN 1.4, elementwise 2.1.
- **Backbone.** Decode attention 4.7 of 9.8 ms with the stock kernel (3.2 with bb_attn at short contexts; more saved at longer ones), GEMMs ~4 ms.
- **Mimi, stock.** fp32 attention 3.4, gathers 2.2, elementwise 2.0, fp32 GEMMs 2.7. With fp16, attention drops to 1.1.

On H100, Mimi fp16 barely helps: 8.2 -> 7.7 ms, because the H100 runs fp32 much faster. The depth kernel is the H100 win.

## Floors

At 224 seats on A100:

| stage | arithmetic | memory | floor |
|---|---|---|---|
| backbone decode | ~0.63 TFLOP | ~2.8 GB weights + ~5 GB of KV at 200-token contexts | about 4-5 ms (KV reads alone ~2.7 ms) |
| depth decoder | ~1.8 TFLOP per frame | — | ~6 ms at peak; ~8-10 ms realistic |

The measured backbone attention with bb_attn is already within ~20% of the KV-bandwidth floor.
