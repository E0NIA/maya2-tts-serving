# Faster serving for Maya 2 Native TTS (A100 and H100)

These are serving-side speedups for [Maya 2 Native](https://huggingface.co/maya-research/maya2-native), Maya Research's
open-weight streaming TTS for 11 Indian languages and English. They ship as small patches on top of the unmodified
[maya2-native inference engine](https://github.com/MayaResearch/maya2-native). Model weights and model numerics are
untouched.

## H100: stock vs optimized vs Maya's published numbers

224 concurrent WebSocket streams on one H100. Stock and optimized ran back to back in the same container, on the same
texts and with the same load client (Maya's own `maya3.bench.load_ws`).

| | Maya official (H100 NVL, bench6k) | stock (our run, H100 80 GB) | **optimized** (our run, same container) |
|---|---|---|---|
| TTFA steady p50 / p90 / p99 | 111 / 134 / 242 ms | 110 / 130 / 188 ms | **92 / 114 / 161 ms** |
| RTF p50 | 0.68 | 0.7 | **0.6** |
| throughput | 323 audio-s/s | 308 audio-s/s | **363 audio-s/s** (+18% vs stock) |
| playback stalls | 0 | 0 | 0 |
| CER, MMS-1b-all (en / hi) | n.a. | 1.84 / 5.03% | 1.90 / 5.12% |
| CER, Qwen3-ASR (en / hi) | 1.74 / 2.05% | 4.16 / 4.20% | 4.12 / 4.36% |

The optimized engine adds two patches: a depth-decoder attention kernel (`depth_attn`) and an fp16 Mimi decoder
(`mimi_fp16`). Full tables are in [docs/RESULTS.md](docs/RESULTS.md).

**Maya's release benchmark (bench6k) is not publicly available.** We measured on `bench_enhi1000`: 500 English and 500
Hindi texts built from FLEURS, with Maya's named voices. The stock row reproduces Maya's published p50 (110 vs 111 ms).
Our texts are different, and so is the H100 variant (80 GB SXM vs NVL), so compare our two columns with each other.
Maya's column is context only. Our Qwen3-ASR CER is higher than Maya's for stock and optimized alike: our texts are
harder, and Maya's scorer is not public. Quality is judged stock vs optimized under the same judge, and there it is
unchanged.

## A100 in one paragraph

On an A100 80 GB the stock engine is **not real time** at 224 streams: RTF 1.2-1.3 and TTFA p99 310-352 ms, with about 15 s of
playback underrun per minute of audio. Maya's stall metric still reports 0 stalls, because frames are late by less
than 100 ms each. The patches change that:

- **`depth_attn` alone** (12 languages): +20% throughput, RTF 1.2 → 1.0, underrun 8.3 s → 0.1 s per audio-minute, TTFA p99 310 → 270 ms. CER is unchanged at 6.65%.
- **Adding the pipelined tick** (English + Hindi): +51% throughput over stock, RTF 1.0, underrun 28 s → 1.7 s per audio-minute. CER is unchanged under both judges.

The full numbers are in [docs/RESULTS.md](docs/RESULTS.md).

## Why it is faster

Maya 2 is a Qwen3-1.7B backbone plus a 555M depth decoder that predicts 31 Mimi codebooks per 80 ms frame, one level
at a time. Profiling at 224 streams ([docs/PROFILES.md](docs/PROFILES.md)) showed two things:

- **The depth decoder's attention was half its cost.** PyTorch sends those calls to FlashAttention, whose 128×128 tiles are mostly padding on sequences of 2-32 positions. A small Triton kernel sized for ≤32 positions halves the depth decoder: 18.7 → 9.8 ms per tick on H100, and 36 → 20 ms on A100.
- **The Mimi decoder ran in fp32 with TF32 off.** fp16 cuts it from 14 to 7 ms per tick on A100, at 62 dB SNR vs fp32. The gain is small on H100.

After those two fixes, the GPU sits idle for 35% of each H100 tick while Python works. That is what the next patches
target.

## Patches (`fast/maya_fast/`)

| patch | what | status |
|---|---|---|
| `depth_attn` | small-T Triton attention for the depth decoder | validated on A100 + H100; CER unchanged |
| `mimi_fp16` (`mimi_tf32`, `mimi_bf16`) | Mimi decoder precision | validated on H100; A100 component test |
| `pipeline` | launch tick k before post-processing tick k-1; sync-free host→GPU copies | validated on A100 (en+hi); CER unchanged |
| `planner`, `fastprompt` | request planning off the critical path; sync-free, bit-identical prompt composition | built + unit-tested; end-to-end pending |
| `bb_attn` | backbone decode attention: one program per (row, KV head), tensor cores, stops at the real length | kernel validated (2-6× per layer); end-to-end pending |
| `depth_topk` | exact top-k sampler without a full sort (identical samples) | kernel validated; end-to-end pending |
| `fastlane` | first frames of new requests from a small batch on a second CUDA stream | experimental: TTFA p50 57 ms in its first run, but the main tick stalled; fix not yet run |

Status, lessons and next steps are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Repository layout

| path | contents |
|---|---|
| `fast/maya_fast/` | the patches; `python -m maya_fast.server` = apply `MAYA_FAST` patches, then run the stock `maya3.server` |
| `modal_bench.py` | Modal harness: server + load client in one container, A/B several engines back to back, CER, profiles |
| `tools/` | load client wrapper (saves audio, adds an underrun metric), profiler, kernel and equivalence tests, text-set builder |
| `data/` | `bench1200.jsonl` (12 languages) and `bench_enhi1000.jsonl` (en + hi), with how they were built |
| `results/a100`, `results/h100` | raw JSON of every benchmark, CER, profile and test quoted in the docs |
| `docs/` | [BENCH](docs/BENCH.md) (how Maya measured, how we measure), [RESULTS](docs/RESULTS.md), [PROFILES](docs/PROFILES.md), [EXPERIMENTS](docs/EXPERIMENTS.md) |

## Reproduce on Modal

You need a [Modal](https://modal.com) account. The weights are public on Hugging Face.

```bash
git clone https://github.com/MayaResearch/maya2-native upstream
git -C upstream checkout c6b376868e268551d065c4206193e96257bef4a1      # the engine version these patches target
mkdir -p patches logs                                                  # empty dir mounted by the harness; local outputs

modal run modal_bench.py::download                                     # weights + Mimi + ECAPA -> Modal volume "maya2"

# H100 A/B: stock, then depth_attn + mimi_fp16, 224 streams, 1,000 en+hi texts, 240 s each
MAYA_GPU=H100 modal run modal_bench.py::main --label h100_enhi --textset bench_enhi1000 \
    --fast "stock;depth_attn,mimi_fp16"

# CER on the saved clips (L4)
modal run modal_bench.py::score --dirs /vol/audio/h100_enhi_stock/lanes224,/vol/audio/h100_enhi_depth_attn+mimi_fp16/lanes224
modal run modal_bench.py::score_qwen --dirs /vol/audio/h100_enhi_stock/lanes224

# per-stage profile
MAYA_GPU=H100 modal run modal_bench.py::prof --label h100_opt --textset bench_enhi1000 --fast depth_attn,mimi_fp16
```

The default GPU is an A100 80 GB. Every clip is saved with a manifest, so quality can be checked afterwards.

## Using the patches without Modal

Install the inference engine as its README describes, then:

```bash
PYTHONPATH=fast MAYA_FAST=depth_attn,mimi_fp16 python -m maya_fast.server \
    --ckpt maya-research/maya2-native --max-seats 224 --capacity 2048
```

## Licence and credits

- Code in this repository: Apache-2.0 (see `LICENSE`).
- Maya 2 Native weights and inference engine: Apache-2.0, © Maya Research. Not redistributed here.
- Kyutai Mimi: CC-BY-4.0.
- Text sets: derived from FLEURS (CC-BY-4.0) and the inference repository's test texts. See [data/README.md](data/README.md).
