"""maya3.bench.load_ws with three additions, everything else is the upstream client:

  1. per-request voice: a jsonl row may carry "voice" (named built-in voice); otherwise --voice / server default.
  2. audio capture: every request's PCM (binary or base64 frames) is buffered in memory during the run and written
     as DIR/<context_id>.wav + DIR/manifest.jsonl after it (no disk I/O inside the timed window).
  3. underrun metric: per request, total playback dry time over ALL gaps (upstream counts a stall only for a single gap
     > 100 ms), plus the number of gaps > 20 ms. Summary adds "underrun".

    python load_ws_save.py <load_ws args...> [--save-dir DIR]

one_request below is upstream's maya3/bench/load_ws.py::one_request with the additions marked "# +".
"""
import asyncio
import base64
import collections
import json
import os
import sys
import time
import wave

from maya3.bench import load_ws as L

AUDIO = collections.defaultdict(bytearray)
VOICES = {}
GAP_S = 0.020


class Playback(L.Playback):
    def __init__(self, sent, prebuffer_s=0.0):
        super().__init__(sent, prebuffer_s)
        self.dry_s = 0.0         # +
        self.gaps20 = 0          # +

    def add(self, t, nbytes):
        if self.first is not None:
            gap = t - self.dry
            if gap > 0:
                self.dry_s += gap
                self.gaps20 += gap > GAP_S
        return super().add(t, nbytes)


async def one_request(ws, row, args, lane, seq, run_start):
    import aiohttp
    cid = f"l{lane}-{seq}"
    msg = {"type": "speak", "context_id": cid, "text": row["text"], "language": row["lang"], "binary": args.binary}
    voice = VOICES.get(row["id"]) or args.voice          # +
    if voice:
        msg["voice"] = voice
    if args.max_frames:
        msg["max_frames"] = args.max_frames
    sent = time.perf_counter()
    pb = Playback(sent, args.prebuffer_ms / 1000)
    rec = {"lane": lane, "seq": seq, "id": row["id"], "lang": row["lang"], "chars": len(row["text"]),
           "sent_s": round(sent - run_start, 4), "status": "error", "code": None, "voice": voice}
    buf = AUDIO[cid]                                      # +
    try:
        await ws.send_json(msg)
        async with asyncio.timeout(args.timeout):
            while True:
                m = await ws.receive()
                t = time.perf_counter()
                if m.type == aiohttp.WSMsgType.BINARY:
                    c, n = L.parse_binary(m.data)
                    if c != cid:
                        raise RuntimeError(f"audio for unexpected context {c}")
                    off = 4 + len(c.encode())             # +
                    buf += m.data[off:off + n]            # +
                    pb.arrivals.append((t - run_start, pb.add(t, n)))
                    continue
                if m.type != aiohttp.WSMsgType.TEXT:
                    raise ConnectionError(f"socket closed ({m.type.name})")
                f = json.loads(m.data)
                if f.get("context_id") not in (cid, None):
                    raise RuntimeError(f"frame for unexpected context {f.get('context_id')}")
                kind = f.get("type")
                if kind == "audio":
                    pcm = base64.b64decode(f["audio"])
                    buf += pcm                            # +
                    pb.arrivals.append((t - run_start, pb.add(t, len(pcm))))
                elif kind == "end":
                    rec.update(status="ok" if pb.audio_s > 0 else "error", code=None if pb.audio_s > 0 else "no_audio",
                               reason=f.get("reason"), server_ttfa_ms=f.get("ttfa_ms"), frames=f.get("frames"))
                    break
                elif kind == "error":
                    rec.update(code=f.get("code"), error=f.get("error"))
                    break
                elif kind == "pong":
                    continue
    except TimeoutError:
        rec.update(code="client_timeout")
        try:
            await ws.send_json({"type": "cancel", "context_id": cid})
        except Exception:
            pass
    except (ConnectionError, RuntimeError) as exc:
        rec.update(code="connection", error=str(exc))
    end = time.perf_counter()
    rec.update(ttfa_ms=round((pb.first - sent) * 1000, 2) if pb.first else None,
               e2e_ms=round((end - sent) * 1000, 2), audio_s=round(pb.audio_s, 4),
               rtf=round((end - sent) / pb.audio_s, 4) if pb.audio_s else None,
               stalls=pb.stalls, stall_ms=round(pb.stall_s * 1000, 2), max_gap_ms=round(pb.max_gap_s * 1000, 2),
               dry_ms=round(pb.dry_s * 1000, 2), gaps20=pb.gaps20)                       # +
    return rec, pb.arrivals


L.one_request = one_request


def main():
    argv = sys.argv[1:]
    save = None
    if "--save-dir" in argv:
        i = argv.index("--save-dir")
        save = argv[i + 1]
        del argv[i:i + 2]
    args = L.build_parser().parse_args(argv)
    args.per_request = True
    texts = {}
    for line in open(args.texts, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            texts[r.get("id")] = r
            if r.get("voice"):
                VOICES[r.get("id")] = r["voice"]
    summary = asyncio.run(L.run(args))
    ok = [r for r in summary["per_request"] if r["status"] == "ok"]
    audio = sum(r["audio_s"] for r in ok)
    summary["underrun"] = {
        "dry_ms": L.pct(r.get("dry_ms") for r in ok),
        "dry_ms_per_audio_min": round(60 * sum(r.get("dry_ms", 0) for r in ok) / max(1e-9, audio), 2),
        "requests_with_gap20_pct": round(100 * sum(r.get("gaps20", 0) > 0 for r in ok) / max(1, len(ok)), 3),
        "gaps20_total": sum(r.get("gaps20", 0) for r in ok)}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if save:
        os.makedirs(save, exist_ok=True)
        with open(os.path.join(save, "manifest.jsonl"), "w", encoding="utf-8") as man:
            for r in summary["per_request"]:
                cid = f"l{r['lane']}-{r['seq']}"
                pcm = bytes(AUDIO.get(cid, b""))
                name = None
                if pcm:
                    name = cid + ".wav"
                    with wave.open(os.path.join(save, name), "wb") as w:
                        w.setnchannels(1)
                        w.setsampwidth(2)
                        w.setframerate(L.SR)
                        w.writeframes(pcm)
                src = texts.get(r.get("id"), {})
                man.write(json.dumps({"cid": cid, "wav": name, "id": r.get("id"), "lang": r.get("lang"),
                                      "category": src.get("category"), "voice": r.get("voice"), "text": src.get("text"),
                                      "status": r.get("status"), "code": r.get("code"), "reason": r.get("reason"),
                                      "ttfa_ms": r.get("ttfa_ms"), "rtf": r.get("rtf"), "audio_s": r.get("audio_s"),
                                      "dry_ms": r.get("dry_ms"), "sent_s": r.get("sent_s")}, ensure_ascii=False) + "\n")
        print(f"saved {sum(1 for v in AUDIO.values() if v)} wavs to {save}", file=sys.stderr)


if __name__ == "__main__":
    main()
