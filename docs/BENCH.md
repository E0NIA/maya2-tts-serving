# Maya2-native serving benchmark: how the release number was measured, and how we measure

Target to beat: Maya's release table, **224 concurrent streams on one H100 NVL, steady-state TTFA p50/p90/p99 =
111/134/242 ms, RTF p50 0.68, 323 audio-s/s, 0 stalls, 0 errors**.

## 1. What the release run was (from the HF card, the GitHub README, ENGINE.md and the code)

| item | release run | source |
|---|---|---|
| GPU | one H100 NVL, 95 GB reported (ENGINE.md's table instead says "H100 80 GB, 224 (capacity 1536)") | card, ENGINE.md |
| server | `python -m maya3.server`, "with its defaults", 224 concurrent streams | README |
| server defaults | bf16 backbone, fp16 depth, guards on, normalise on, `busy_frac 0.75`, `busy_admit 4`, `max_admit_per_tick 8`, `max_inline_rows 384`, `max_pending = max_seats`, `queue_deadline 2000 ms`, `capacity 2048` | engine.py / server.py |
| `--max-seats` | not stated. The server's default is 64, which cannot give 111 ms p50 at 224 streams, so 224 (or more) must have been passed | inference |
| load client | `maya3.bench.load_ws`: closed loop, one WebSocket per lane, exactly one utterance in flight per lane | README, load_ws.py |
| frames | not stated. load_ws defaults to base64 JSON frames; ENGINE.md shows both base64 and binary | load_ws.py |
| texts | **bench6k**: 6,000 held-out texts, 500 per language, 31 content categories, 1-50 words, 20.3 h of audio (12.2 s per text on average). **Not published** (not on GitHub, the HF repo or Maya's HF datasets) | card |
| voices | the same run produced the quality bench clips, and the card says "no benchmark clip spoke a built-in voice name", so the run used the 20 built-in **named** voices (`{Name}: text` prompt). All 20 voices in `voices.json` are `mode: named` | card, voices.json |
| length | the whole set was served once: 20.3 h at 323 audio-s/s comes to about 3.8 min of wall time, about 27 requests per lane | arithmetic |

### What the metrics mean (load_ws.py)

- **TTFA** = client clock from `speak` sent to the first audio frame received. It includes queueing for a seat,
  text normalisation, the admission tick, and the WebSocket hop.
- **Steady state** = excludes the ramp and the drain. The exact window is not defined anywhere. The complete run, which includes
  ramp and drain, has p99 774 ms; the card attributes the drain tail to admission queuing.
- **RTF** = (end received - sent) / audio seconds, per request. It includes TTFA. At full load RTF is about tick_ms / 80.
- **audio-s/s** = audio received inside the duration window divided by the window length.
- **Stalls**: playback starts at the first audio. A stall is counted only when **one gap exceeds 100 ms** after the
  buffer ran dry. Underruns shorter than 100 ms are not counted. So a stream with RTF 1.05 misses its 80 ms deadline on
  every frame by a few ms, sounds choppy all the way through, and still reports **0 stalls**. "0 stalls" alone does not
  prove real time. `max_gap_ms` is recorded, but the summary does not show it.

## 2. Results

All measured numbers (A100 and H100, stock and patched) are in [RESULTS.md](RESULTS.md), and the raw JSON is in `results/`.

## 3. Protocol for our runs from now on

1. **Server**: stock `maya3.server` flags `--max-seats 224 --capacity 2048`, every other setting at its default. Our
   engine gets the same flags. Any tuned knob is reported as a separate row, never folded into "ours".
2. **Client**: upstream `load_ws` logic, unmodified, apart from a wrapper that does the following:
   - assigns a **named voice per request**, round-robin over the voices that list the text's language;
   - uses **base64 frames** (the load_ws default), with binary as a secondary row;
   - keeps the audio in memory and writes WAV files plus `manifest.jsonl` after the timed window
     (`/vol/audio/<label>/lanes<N>/` on volume `maya2`);
   - adds an **underrun metric**: per request, the total dry time over all gaps, plus the count of gaps over 20 ms.
     This sits alongside the upstream >100 ms stall count, so a stream that is slower than real time cannot pass as 0 stalls.
3. **Load**: 224 lanes, 10 s ramp, 240 s window (about the length of the release run), then drain.
   - **Steady** = requests sent in [ramp + 20 s, window end].
   - **Complete run** = all requests.
   - Both are reported, as p50/p90/p99.
4. **Pass criteria for "beats the release"**, all of them on the same run:
   - TTFA steady p99 < 242 ms;
   - RTF p99 < 1.0, which is stricter than the release's p50 0.68 but is what real-time playback needs;
   - 0 stalls (>100 ms) and an underrun rate of about 0;
   - 0 errors;
   - audio-s/s reported alongside.
5. **A/B in one container**: the stock engine and our engine run back-to-back in the same container, with the same
   texts, seeds, voices and lanes. Bandwidth varies between containers, so numbers from different containers are not compared.
6. **Quality gate**: CER of the saved clips with `facebook/mms-1b-all` (all 12 languages, ungated), against
   the server's own normaliser output with `[tags]` and punctuation removed. It is reported overall, per language,
   and as the share of clips above 50% CER. Ours must match stock within noise on the same texts. The absolute value
   is not comparable to the card's 3.4%, which came from different ASR judges.
7. **Text set**: **bench1200** (`data/bench1200.jsonl`, see `data/README.md`): 100 texts for each of the 12 languages,
   2-50 words, about 12.7 s of audio per text, built from FLEURS plus the repo's agent texts, with a named voice on each row.
   A 240 s window at 224 lanes serves each text about 4-5 times. For speed every request counts; for CER, the first
   clip of each text is scored, so 1,200 clips.

### How to run

```
modal run modal_bench.py::main --label upstream_a100        # defaults: 224 lanes, 224 seats, capacity 2048,
                                                          # bench1200, base64 frames, 240 s window, 10 s ramp, 20 s warm
modal run modal_bench.py::score --dirs /vol/audio/upstream_a100/lanes224
```

Output:
- `logs/bench_<label>_<t>.json` (local, git-ignored; curated copies live in `results/`): for steady and complete run,
  TTFA, RTF, underrun, stalls, audio-s/s, and the server command;
- `logs/cer_*.json`: CER overall, per language and per category;
- the WAV files and `manifest.jsonl` on volume `maya2` under `/vol/audio/<label>/lanes<N>/`.

## 4. Open questions that change the numbers

- Release `--max-seats` (224 vs 256) and capacity (2048 vs 1536): both move tick time.
- Release frame encoding (base64 vs binary): ENGINE.md shows about 20 ms of p99 difference.
- The exact steady-state window.
