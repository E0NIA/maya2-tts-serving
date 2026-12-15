"""X5: first-frame fast lane.

Stock (and X2/X3): a new request is admitted only at the start of an engine iteration and its first frame comes out of
the full 224-seat tick, so TTFA ~ wait for the iteration boundary (~0.5 tick) + one full tick (+ queueing in bursts).

FastLaneEngine (on top of PlannedEngine):
  * the engine thread does not block on the main tick's event; it polls it, and in between it services a LANE:
    admits pending requests as soon as they arrive and runs their prefill + first LANE_FRAMES frames as a small batch
    on a second CUDA stream, concurrently with the main tick;
  * lane frames are delivered as soon as the lane batch completes; after LANE_FRAMES frames a seat joins the main tick.
  * lane graphs are SHALLOW copies of the main StaticBackbone / FastDepth / StaticMimi: their own CUDA graphs and
    graph memory pools (two graphs from one pool must not replay concurrently), but the same per-slot state tensors
    (backbone KV + lengths, codec conv/attention state, depth speaker table + RNG counters), so a seat moves from lane
    to main with nothing copied. Lane and main touch disjoint slots; the only shared row is the padding (dummy) slot,
    whose contents are garbage by design.
Same model, same sampler streams per request (per-row Philox seeds), same guards: only where and when a seat's first
frames are computed differs.
"""
import collections
import copy
import time

import numpy as np
import torch

from maya3 import engine as E
from maya_fast.planner import PlannedEngine

LANE_FRAMES = 2
LANE_BUCKETS = (1, 2, 4, 8, 16)
LANE_ROWS = (8, 16, 32, 64, 128, 256, 400)


class FastLaneEngine(PlannedEngine):
    def _build_fast(self):
        super()._build_fast()
        lb = copy.copy(self.backbone)
        lb.graphs, lb.pool = {}, None
        lb.batch_buckets = tuple(sorted(set(LANE_ROWS) | {self.max_rows}))
        ld = copy.copy(self.depth)
        ld.graphs, ld.pool = {}, None
        ld.batch_buckets = LANE_BUCKETS
        lc = copy.copy(self.codec)
        lc._buckets, lc._pool = {}, None
        lc.batch_buckets = LANE_BUCKETS
        self.lane_bb, self.lane_depth, self.lane_codec = lb, ld, lc
        self._lane_stream = torch.cuda.Stream(device=self.device)
        n = LANE_BUCKETS[-1]
        self._lane_hosts = [torch.empty(n, 2 + E.FRAME // 4, dtype=torch.int64).pin_memory() for _ in range(2)]
        self._lane_flip = 0
        self._lane_fl = None          # lane batch in flight
        self._lane_seats = []         # seats in the lane that still need frames
        self._lane_ready = []         # seats that finished their lane frames: join the main tick next iteration
        self._lane_ready_evt = None
        self.lane_stats = collections.Counter()
        self._deferred = collections.deque()

    def warmup(self):
        out = super().warmup()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.cuda.stream(self._lane_stream):
            self.lane_bb.warmup()
            self.lane_depth.warmup()
            self.lane_codec.warmup()
        torch.cuda.synchronize()
        self._reclaim()
        self.lane_warmup_s = time.perf_counter() - t0
        return out

    # ---------------------------------------------------------------- loop
    def _loop(self):
        try:
            with torch.inference_mode():
                while True:
                    with self._cv:
                        while not self._stop and not self._pending and not self.active and not self._calls \
                                and self._inflight is None and self._lane_fl is None and not self._lane_seats \
                                and not self._lane_ready:
                            self._cv.wait(0.5)
                        if self._stop:
                            break
                    self._run_calls()
                    self._tick()
        except BaseException as exc:  # pragma: no cover
            import traceback
            traceback.print_exc()
            self.failed = f"{type(exc).__name__}: {exc}"
        finally:
            with self._cv:
                jobs = list(self._pending) + [s.req for s in self.active] + [s.req for s in self._lane_seats]
                self._pending.clear()
            for r in jobs:
                self._emit(r, "error", {"code": "unavailable", "error": self.failed or "engine stopped"})
            self.active = []

    @torch.inference_mode()
    def _tick(self):
        if not self._pipe:
            return super()._tick()
        t0 = time.perf_counter()
        for group in (self.active, self._lane_seats, self._lane_ready):
            for s in group:
                if s.req.cancelled and not s.dead:
                    s.dead = True
                    self._release(s)
                    self._emit(s.req, "error", {"code": "cancelled", "error": "cancelled"})
        self.active = [s for s in self.active if not s.dead]
        self._lane_seats = [s for s in self._lane_seats if not s.dead]
        self._lane_ready = [s for s in self._lane_ready if not s.dead]
        if self._pending and any(r.cancelled for r in self._pending):
            with self._cv:
                gone = [r for r in self._pending if r.cancelled]
                self._pending = collections.deque(r for r in self._pending if not r.cancelled)
            for r in gone:
                self._emit(r, "error", {"code": "cancelled", "error": "cancelled"})
        progressed = self._lane_service()
        if self._lane_ready:   # lane seats join the main tick; their h/feedback were written on the lane stream
            torch.cuda.current_stream(self.device).wait_event(self._lane_ready_evt)
            self.active = self.active + self._lane_ready
            self._lane_ready = []
        t1 = time.perf_counter()
        prev = self._inflight
        self._inflight = self._launch([], [])
        t2 = time.perf_counter()
        B = self._post(prev) if prev is not None else 0
        t3 = time.perf_counter()
        if prev is None and self._inflight is None and not progressed:
            self._lane_wake.wait(0.001)     # only lane work (or nothing): do not spin
            self._lane_wake.clear()
        if prev is not None:
            self.stats["ticks"] += 1
            self.tick_ms.append((t3 - t0) * 1e3)
            self.phase_ms = {"admit": round((t1 - t0) * 1e3, 2), "launch": round((t2 - t1) * 1e3, 2),
                             "wait_post": round((t3 - t2) * 1e3, 2), "batch": B, "prefill_rows": 0,
                             "lane": dict(self.lane_stats)}

    def _post(self, fl):
        """Wait for the main tick's event, servicing the lane while the GPU works. Idle waits block on an Event that
        submit() sets (1 ms cap), so the engine thread re-takes the GIL a few dozen times per tick, not thousands."""
        evt = fl["evt"]
        while not evt.query():
            if not self._lane_service():
                if self._pending and self._lane_fl is None and (self.free or self._deferred):
                    continue
                self._lane_wake.wait(0.001)
                self._lane_wake.clear()
        return super()._post(fl)

    def start(self):
        import sys
        self._lane_wake = getattr(self, "_lane_wake", None) or __import__("threading").Event()
        sys.setswitchinterval(0.001)    # the engine thread must get the GIL back quickly between GPU waits
        return super().start()

    def submit(self, *a, **k):
        req = super().submit(*a, **k)
        w = getattr(self, "_lane_wake", None)
        if w is not None:
            w.set()
        return req

    # ---------------------------------------------------------------- slot reuse across streams
    def _release(self, s):
        """A freed slot may still be written by a main tick already in flight (pipelined ticks compute finished seats
        speculatively). The lane binds slots on another stream, so a slot returns to the free list only once an event
        recorded after the release (same stream as everything that touched it) has completed."""
        super()._release(s)
        if self.free and self.free[-1] == s.slot:
            self.free.pop()
        ev = torch.cuda.Event()
        ev.record()
        self._deferred.append((s.slot, ev))

    def _reclaim(self):
        while self._deferred and self._deferred[0][1].query():
            self.free.append(self._deferred.popleft()[0])

    # ---------------------------------------------------------------- lane
    def _lane_service(self):
        self._reclaim()
        progressed = False
        fl = self._lane_fl
        if fl is not None and fl["evt"].query():
            self._lane_fl = None
            super()._post(fl)               # stock delivery, stops and guards for the lane seats
            keep = []
            for s in fl["seats"]:
                if s.dead:
                    continue
                if s.frames >= LANE_FRAMES:
                    self._lane_ready.append(s)
                    self._lane_ready_evt = fl["evt"]
                else:
                    keep.append(s)
            self._lane_seats = keep
            self.lane_stats["batches"] += 1
            progressed = True
        if self._lane_fl is None:
            room = LANE_BUCKETS[-1] - len(self._lane_seats)
            new, prefills = [], []
            if room > 0 and self._pending and self.free:
                cap = self.cfg.max_admit_per_tick
                self.cfg.max_admit_per_tick = min(cap, room)
                try:
                    with torch.cuda.stream(self._lane_stream):
                        new, prefills = self._admit()
                finally:
                    self.cfg.max_admit_per_tick = cap
            if new or self._lane_seats:
                self._lane_fl = self._launch_lane(new, prefills)
                self.lane_stats["admitted"] += len(new)
                progressed = True
        return progressed

    def _launch_lane(self, new, prefills):
        with torch.cuda.stream(self._lane_stream):
            dec = [s.slot for s in self._lane_seats]
            if dec or prefills:
                idx = self._dev_index(dec) if dec else None
                if prefills:
                    h, last = self.lane_bb.step_mixed(dec, self.feedback[idx] if dec else None, prefills)
                    for (slot, _), hid in zip(prefills, last):
                        self.h[slot] = hid
                else:
                    h = self.lane_bb.step(dec, self.feedback[idx])
                if dec:
                    self.h[idx] = h
            seats = self._lane_seats + new
            self._lane_seats = seats
            slots = [s.slot for s in seats]
            B = len(slots)
            idx = self._dev_index(slots)
            h = self.h[idx]
            code, cb0 = self._cb0(h, idx)
            codes, fb = self.lane_depth(slots, h, cb0)
            self.feedback[idx] = fb.to(self.feedback.dtype)
            pcm = self.lane_codec.decode(slots, codes)
            pcm16 = (pcm.clamp(-1, 1) * 32767).round().to(torch.int16)
            packed = torch.cat([code[:, None], cb0[:, None], pcm16.view(torch.int64).view(B, E.FRAME // 4)], 1)
            host = self._lane_hosts[self._lane_flip][:B]
            self._lane_flip ^= 1
            host.copy_(packed, non_blocking=True)
            evt = torch.cuda.Event()
            evt.record(self._lane_stream)
        return {"seats": list(seats), "host": host, "evt": evt}


def patch_engine():
    from maya_fast.pipeline import _PSeat, patch_fast_depth_slots
    import maya3.api as api
    patch_fast_depth_slots()
    E._Seat = _PSeat
    api.Engine = FastLaneEngine
    return api
