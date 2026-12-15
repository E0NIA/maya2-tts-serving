# Experiments: status and next steps

Each experiment is a patch in `fast/maya_fast/`, applied on top of the unmodified maya3 server:
`python -m maya_fast.server <maya3.server args>`, with `MAYA_FAST=<comma list>`. Results are in [RESULTS.md](RESULTS.md),
profiles in [PROFILES.md](PROFILES.md).

| id | patch | what it does | status | evidence |
|---|---|---|---|---|
| X1 | `depth_attn` | Triton small-T attention in the depth decoder in place of SDPA/FlashAttention (128x128 tiles on 2-32 positions) | **validated** A100 + H100, CER unchanged | a100/04, a100/05, h100/01 |
| X6a | `mimi_fp16` | Mimi decoder in fp16 (stock: fp32, TF32 off); also `mimi_tf32`, `mimi_bf16` | **validated** on H100 (CER unchanged); A100 component test only | a100/08, h100/01 |
| X2 | `pipeline` | launch tick k on the GPU before the host post-processes tick k-1; sync-free index copies (pinned rings) | **validated** on A100 en+hi, CER unchanged; not yet run on H100 | a100/06, a100/07 |
| X3 | `planner` | plan new requests (prompt build) on a planner thread and a side CUDA stream; inline plans also on the side stream | built; profiled only (approx.) | a100/11, a100/12 |
| X3b | `fastprompt` | sync-free prompt composition for text-only prompts, speaker anchor cached per voice | **bit-identical** prompts; not benchmarked end to end | a100/13, a100/14 |
| X7a | `bb_attn` | backbone decode attention: one program per (row, KV head), tensor cores, loop only to the real length | kernel validated (2-6x per layer); not benchmarked end to end | a100/09 |
| X8a | `depth_topk` | exact bisection top-k sampler (identical samples, no full sort) | kernel validated; not benchmarked end to end | a100/10 |
| X5 | `fastlane` | first frames of new requests from a small batch on a second CUDA stream, then hand-over to the main tick | **experimental**: first live run cut TTFA p50 to 57 ms but the main tick stalled (GIL convoy from spin-polling); the event-based fix has not been run | — |
| X4 | (server flags) | admission tuning (`--busy-admit`, `--busy-frac`) | not run | — |
| X9 | — | move WebSocket/base64/normalisation out of the engine's Python process | not started | — |

## What we learned

1. **The depth decoder's attention was the single largest waste.** FlashAttention's 128x128 tiles ran on sequences of at most 32 positions and cost half of the depth decoder. A 60-line kernel fixes it, and the fix carries straight over to H100.
2. **On A100 the stock engine is not real time at 224 streams, but Maya's stall metric reports 0 stalls.** Frames are steadily late by less than 100 ms. Report underrun and RTF p99 next to stalls.
3. **Once GPU work shrinks, the host becomes the bottleneck.**
    - Hidden host syncs throttle the pipelined tick: `torch.tensor(list, device=cuda)`, pageable `copy_`, and `bool(tensor.any())` inside prompt composition.
    - Request planning costs 3 ms isolated and about 10 ms under load.
    - On H100 after X1, 13.7 of a 38.9 ms tick is host time.
4. **Mimi precision matters on A100 (−7 ms per tick) but barely on H100 (−0.5 ms).**

## Next steps, in order

1. **H100 pipeline run.** Run `depth_attn,mimi_fp16,pipeline` on H100 against stock on bench_enhi1000. Host idle is 35% of the H100 tick, so this is likely the largest remaining H100 gain.
2. **Planning off the critical path.** Benchmark `planner,fastprompt` end to end (A100 and H100). Target: GPU idle per tick from 14-24 ms to a few ms.
3. **Fast lane.** Rerun the profile with the event-based wait, then a full benchmark. Target: TTFA p50 ~40-60 ms at 224 streams.
4. **Kernels.** Benchmark `bb_attn` and `depth_topk` end to end. Next kernel work:
    - fuse GELU and the elementwise ops into the depth GEMMs;
    - Mimi window attention.
5. **Full cumulative ablation on bench1200 (12 languages) and bench_enhi1000.** Run `stock -> +X1 -> +X2 -> +X3 -> +X6 -> +X7 -> +X8 -> +X5`, plus an X4 row. Each configuration gets CER from both judges.
6. **Server process split (X9) and FP8 on H100.** FP8 needs its own CER gate.
