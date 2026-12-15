# Results

Every number below comes from a JSON file in `results/`. Every A/B ran stock and modified engines one after the
other in the same Modal container, on the same texts, the same 224 lanes and the same load client. Protocol:
[BENCH.md](BENCH.md). Abbreviations:

- TTFA = time to first audio, client-side; "steady" excludes ramp and drain;
- RTF = real-time factor;
- audio-s/s = seconds of audio delivered per wall second;
- underrun = total playback-buffer dry time (our metric; Maya's stall counter only counts gaps over 100 ms).

## H100: stock vs optimized vs Maya's published figures

`results/h100/01_*`. H100 80 GB HBM3 (Modal; Maya's release run used an H100 NVL), 224 lanes, 240 s window,
base64 frames, `--max-seats 224 --capacity 2048`, bench_enhi1000 (500 English + 500 Hindi texts, named voices).

| | Maya release (H100 NVL, bench6k) | stock maya3 (ours) | + depth attention kernel + fp16 Mimi |
|---|---|---|---|
| TTFA steady p50 / p90 / p99 | 111 / 134 / 242 ms | 110 / 130 / 188 ms | **92 / 114 / 161 ms** |
| TTFA complete run p50 / p99 | 115 / 774 ms | 109 / 188 ms | 91 / 161 ms |
| RTF p50 / p99 | 0.68 / n.a. | 0.7 / 0.8 | **0.6 / 0.7** |
| throughput | 323 audio-s/s | 308 audio-s/s | **363 audio-s/s** |
| requests in the 240 s window | n.a. | 8,740 | 10,298 |
| stalls (> 100 ms) / underrun | 0 / n.a. | 0 / 0.05 ms per audio-min | 0 / 0.03 ms per audio-min |
| server tick p50 / p99 | n.a. | 53.8 / 70.4 ms | 46.9 / 63.4 ms |
| CER, MMS-1b-all (en / hi), 1,000 clips | n.a. | 3.34% (1.84 / 5.03) | 3.41% (1.90 / 5.12) |
| CER, Qwen3-ASR-1.7B (en / hi), 1,000 clips | 1.74 / 2.05% | 4.18% (4.16 / 4.20) | 4.23% (4.12 / 4.36) |
| clips over 50% CER (MMS / Qwen) | 0.15% (consensus) | 0.2% / 0.1% | 0.3% / 0.1% |

How to read the table:

- **The setup reproduces Maya's figure.** Our stock run's steady p50 is 110 ms against Maya's published 111 ms.
- **What differs from Maya's run.** Our text set is different (bench6k is not public), and so is the H100 variant.
- **The comparison that counts.** Stock and optimized ran in the same container on the same texts.
- **Quality.** CER is equal under both judges within run-to-run noise. The audio is sampled, so per-language CER moves by a few tenths of a point in both directions between runs.
- **Why our Qwen3-ASR CER is higher than Maya's.** Our texts are FLEURS-based, mostly longer, news-style sentences, and their exact scorer is not public. Stock scores the same on them.

## A100 80 GB

### Stock engine, 224 seats

| run | file | GPU | texts | TTFA steady p50 / p90 / p99 | RTF p50 / p99 | audio-s/s | underrun |
|---|---|---|---|---|---|---|---|
| sweep, 224 lanes | 01 | A100 PCIe | 38 repo texts, plain voice, binary, capacity 1536 | 167 / 192 / 211 ms | 1.06 / 1.10 | 206 | not measured |
| full protocol | 02 | A100 SXM | bench1200 (12 languages), named voices, base64 | 196 / 241 / 352 ms | 1.3 / 1.5 | 172 | 15.0 s per audio-min, 98% of requests |

Stock on A100 is not real time at 224 streams. Maya's stall metric still reports 0 stalls, because every frame is
late by less than 100 ms. That is the reason for the underrun metric.

Stock concurrency sweep (file 01, A100 PCIe, 38 repo texts):

| lanes | TTFA steady p50 / p99 | RTF p50 | audio-s/s | tick p50 |
|---:|---|---:|---:|---:|
| 1 | 21 / 30 ms | 0.18 | 5.5 | 14.3 ms |
| 64 | 69 / 90 ms | 0.42 | 148 | 30.5 ms |
| 128 | 106 / 131 ms | 0.66 | 189 | 47.2 ms |
| 160 | 123 / 154 ms | 0.78 | 198 | 55.9 ms |
| 224 | 167 / 211 ms | 1.06 | 206 | 73.1 ms |

### A/B 1: depth attention kernel, bench1200 (12 languages), A100 PCIe (file 05)

| | stock | + depth_attn |
|---|---|---|
| audio-s/s | 190 | **227** (+20%) |
| TTFA steady p50 / p90 / p99 | 180 / 212 / 310 ms | **150 / 184 / 270 ms** |
| RTF p50 / p99 | 1.2 / 1.3 | **1.0 / 1.1** |
| underrun per audio-min / requests with a gap over 20 ms | 8.3 s / 98% | **0.11 s / 6%** |
| tick p50 / p99 | 82 / 111 ms | **67 / 98 ms** |
| CER MMS, 12 languages | 6.65% | 6.65% |
| clips over 50% CER | 0.34% | 0.50% |

### A/B 2: + pipelined tick, en+hi only (200 texts), A100 SXM (file 06)

| | stock | + depth_attn | + depth_attn + pipeline |
|---|---|---|---|
| audio-s/s | 144 | 158 | **218** (+51%) |
| TTFA steady p50 / p99 | 231 / 403 ms | 212 / 396 ms | 219 / **352 ms** |
| RTF p50 / p99 | 1.5 / 1.7 | 1.4 / 1.6 | **1.0 / 1.3** |
| underrun per audio-min | 28.4 s | 21.0 s | **1.7 s** |
| stalls (> 100 ms) | 93 | 308 | 1 |
| tick p50 / p99 | 116 / 155 ms | 105 / 153 ms | **73 / 116 ms** |
| CER MMS (en / hi) | 3.75% (2.53 / 5.13) | 3.72% (2.55 / 5.03) | 3.76% (2.60 / 5.07) |
| CER Qwen3-ASR (en / hi) | 3.53% (3.47 / 3.60) | 3.55% (3.46 / 3.65) | 3.60% (3.23 / 4.02) |

Why depth_attn shows more stalls than stock:

- Both configurations are slower than real time on this subset.
- The > 100 ms stall counter only counts tick spikes, and depth_attn admitted more requests, so it had more spiky admission ticks.
- Total silence (underrun) fell 26%.

## Component tests (A100)

| test | file | result |
|---|---|---|
| depth attention kernel vs SDPA, every depth call shape | 04 | max abs diff 0.002 (fp16); per call 36-45 us vs 150-170 us; depth frame at B=224: 34.8 -> 20.1 ms; greedy codes 99.0% identical (stock vs stock 100%), differences are near-ties flipped by rounding |
| Mimi decoder precision, 224 real re-encoded clips x 60 frames | 08 | fp32 25.0 ms/frame; TF32 11.9 ms (SNR 67 dB); bf16 7.0 ms (44 dB); **fp16 7.0 ms (62 dB median, 48 dB worst)** |
| backbone decode attention vs stock kernel, 224 rows, Qwen3-1.7B shapes | 09 | 2-6x faster per layer (e.g. 472 -> 161 us at positions 40-520), 1.3-1.7 TB/s KV streaming, max diff 0.002-0.008 (bf16) |
| depth top-k sampler (exact bisection) | 10 | identical samples (100% sampled and greedy over 31 levels x 20 draws x 224 rows), 79 -> 49 us per call |
| sync-free prompt composition | 14 | prompt embeddings bit-identical (max diff 0.0 on 600 requests); 1.84 -> 1.17 ms per plan on an idle GPU |
| request planning cost | 13 | 3.0 ms per request when isolated, of which prompt composition 2.5 ms; ~10 ms under load (host syncs behind the running tick) |

Per-stage profiles are in [PROFILES.md](PROFILES.md).
