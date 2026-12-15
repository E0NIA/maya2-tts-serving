"""Pipelined engine tick: the GPU work of tick k is launched BEFORE the host post-processes tick k-1.

Stock maya3.Engine._tick is strictly serial:
    admit (host) -> launch backbone/cb0/depth/mimi -> D2H + SYNC -> deliver audio, guards, releases (host)
so the GPU idles during the host phases (11 ms per tick at 224 seats on A100: admit 6.9 + post 2.9 + launch gaps).

PipelinedEngine._tick:
    1. cancellations, admission (as stock)
    2. LAUNCH tick k for every active seat (seats that tick k-1 is about to finish are included: speculative)
    3. SYNC tick k-1 (usually already done) and post-process it (as stock: deliver, guards, finish/release),
       while the GPU runs tick k
Every dependency between ticks except the active-seat list lives on the GPU (h, feedback, frame counters, RNG
counters, codec/KV state) and is stream-ordered, so tick k sees exactly the state stock would give it.
Differences from stock, all one frame and all rare:
  * a seat that tick k-1 finishes (AEOS, cap, guard stop, cancel) is still computed in tick k; that frame is dropped
    and never delivered (the delivered audio is the same as stock);
  * the loop guard's EOS boost (aeos_bias, written in post-processing) reaches cb0 one frame later than stock;
  * a slot freed by tick k-1 can be re-admitted from tick k+1 (stock: tick k). With a closed-loop client the next
    request cannot arrive before the 'end' of the previous one is delivered, so this costs nothing in practice.
Host buffers alternate (two pinned buffers) so tick k's D2H never overwrites what post-processing of k-1 reads.
"""
import collections
import time

import numpy as np
import torch

from maya3 import engine as E
from maya3 import guards as G


class _PSeat(E._Seat):
    """Stock seat + a `dead` flag: set when the seat is finished/cancelled while a later tick still holds it."""
    __slots__ = ("dead",)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dead = False


class PipelinedEngine(E.Engine):
    def _build_fast(self):
        super()._build_fast()
        n = self.cfg.max_seats
        self._hosts = [self._host, torch.empty(n, 2 + E.FRAME // 4, dtype=torch.int64).pin_memory()]
        self._flip = 0
        self._inflight = None
        self._pipe = True
        # pinned staging ring for host->device index copies: torch.tensor(list, device='cuda') and copy_ from pageable
        # memory synchronise the stream, i.e. the host would wait for the PREVIOUS tick and the pipeline would stall
        R = 16
        rows = self.max_rows + 8
        self._ring = [torch.empty(rows, dtype=torch.long).pin_memory() for _ in range(R)]
        self._ring_ev = [None] * R
        self._ring_i = 0

    def _dev_index(self, vals):
        """List of ints -> CUDA long tensor, without a host sync (pinned ring + non_blocking copy)."""
        i = self._ring_i
        self._ring_i = (i + 1) % len(self._ring)
        if self._ring_ev[i] is not None:
            self._ring_ev[i].synchronize()       # the copy issued len(ring) calls ago; long done
        n = len(vals)
        buf = self._ring[i][:n]
        buf.copy_(torch.as_tensor(vals, dtype=torch.long))
        out = torch.empty(n, dtype=torch.long, device=self.device)
        out.copy_(buf, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self._ring_ev[i] = ev
        return out

    def warmup(self):
        self._pipe = False          # stock serial ticks during warmup (its loop drains pending/active only)
        try:
            return super().warmup()
        finally:
            self._pipe = True

    # ---------------------------------------------------------------- loop: also drain the in-flight tick
    def _loop(self):
        try:
            with torch.inference_mode():
                while True:
                    with self._cv:
                        while not self._stop and not self._pending and not self.active and not self._calls \
                                and self._inflight is None:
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
                jobs = list(self._pending) + [s.req for s in self.active]
                self._pending.clear()
            for r in jobs:
                self._emit(r, "error", {"code": "unavailable", "error": self.failed or "engine stopped"})
            self.active = []

    # ---------------------------------------------------------------- tick
    @torch.inference_mode()
    def _tick(self):
        if not self._pipe:
            return super()._tick()
        t0 = time.perf_counter()
        keep = []
        for s in self.active:
            if s.req.cancelled:
                s.dead = True
                self._release(s)
                self._emit(s.req, "error", {"code": "cancelled", "error": "cancelled"})
            else:
                keep.append(s)
        self.active = keep
        if self._pending and any(r.cancelled for r in self._pending):
            with self._cv:
                gone = [r for r in self._pending if r.cancelled]
                self._pending = collections.deque(r for r in self._pending if not r.cancelled)
            for r in gone:
                self._emit(r, "error", {"code": "cancelled", "error": "cancelled"})
        new, prefills = self._admit()
        t1 = time.perf_counter()
        prev = self._inflight
        self._inflight = self._launch(new, prefills)
        t2 = time.perf_counter()
        B = self._post(prev) if prev is not None else 0
        t3 = time.perf_counter()
        if prev is not None:
            self.stats["ticks"] += 1
            self.tick_ms.append((t3 - t0) * 1e3)
            self.phase_ms = {"admit": round((t1 - t0) * 1e3, 2), "launch": round((t2 - t1) * 1e3, 2),
                             "wait_post": round((t3 - t2) * 1e3, 2), "batch": B,
                             "prefill_rows": sum(int(x.shape[0]) for _, x in prefills)}

    def _launch(self, new, prefills):
        dec = [s.slot for s in self.active]
        if dec or prefills:
            idx = self._dev_index(dec) if dec else None
            if prefills:
                h, last = self.backbone.step_mixed(dec, self.feedback[idx] if dec else None, prefills)
                for (slot, _), hid in zip(prefills, last):
                    self.h[slot] = hid
            else:
                h = self.backbone.step(dec, self.feedback[idx])
            if dec:
                self.h[idx] = h
        self.active = self.active + new
        if not self.active:
            return None
        seats = list(self.active)
        slots = [s.slot for s in seats]
        B = len(slots)
        idx = self._dev_index(slots)
        h = self.h[idx]
        code, cb0 = self._cb0(h, idx)
        codes, fb = self.depth(slots, h, cb0)
        self.feedback[idx] = fb.to(self.feedback.dtype)
        pcm = self.codec.decode(slots, codes)
        pcm16 = (pcm.clamp(-1, 1) * 32767).round().to(torch.int16)
        packed = torch.cat([code[:, None], cb0[:, None], pcm16.view(torch.int64).view(B, E.FRAME // 4)], 1)
        host = self._hosts[self._flip][:B]
        self._flip ^= 1
        host.copy_(packed, non_blocking=True)
        evt = torch.cuda.Event()
        evt.record()
        return {"seats": seats, "host": host, "evt": evt}

    def _post(self, fl):
        """Stock post-processing for one completed tick; seats already finished (dead) are skipped."""
        cfg = self.cfg
        fl["evt"].synchronize()
        seats = fl["seats"]
        hv = fl["host"].numpy()
        stop_l = hv[:, 0].tolist()
        cb0_l = hv[:, 1]
        pcm_np = hv[:, 2:].view(np.int16)
        now = time.perf_counter()
        finished = []
        g = cfg.guards
        check = []
        for i, s in enumerate(seats):
            if getattr(s, "dead", False):
                continue
            req = s.req
            s.new = False
            if stop_l[i]:
                finished.append((s, E.REASONS[stop_l[i]]))
                continue
            s.frames += 1
            req.frames += 1
            if req.t_first is None:
                req.t_first = now
            self._emit(req, "audio", pcm_np[i].copy())
            s.hist[:-1] = s.hist[1:]
            s.hist[-1] = cb0_l[i]
            if s.frames >= s.cap:
                if s.req.max_frames and s.req.frames >= s.req.max_frames:
                    reason = "max_frames"
                elif g.enabled and s.cap < s.loose_cap:
                    reason = "cap_guard"
                else:
                    reason = "cap"
                finished.append((s, reason))
            elif g.enabled and g.loop and s.frames >= g.start and s.frames % g.every == 0 and \
                    not any(a <= s.frames <= b for a, b in s.suspend):
                check.append(i)
        if check:
            W = np.stack([seats[i].hist for i in check])
            n = np.array([seats[i].frames for i in check])
            hits = G.loop_detect_batch(W, n, g)
            fin_ids = {id(f[0]) for f in finished}
            for i, hit in zip(check, hits):
                s = seats[i]
                if id(s) in fin_ids:
                    continue
                if hit is not None and g.mode == "boost":
                    if s.boost_at is None:
                        s.boost_at = s.frames
                        s.n_boost += 1
                        self.aeos_bias[s.slot] = g.boost
                    if s.frames - s.boost_at >= g.backstop:
                        finished.append((s, "loop_backstop"))
                elif hit is not None:
                    finished.append((s, "loop_" + hit.split(":")[0]))
                elif s.boost_at is not None:
                    self.aeos_bias[s.slot] = 0.0
                    s.boost_at = None
        if finished:
            for s, reason in finished:
                s.dead = True
                self._release(s)
                self._finish_piece(s, reason)
            self.active = [s for s in self.active if not getattr(s, "dead", False)]
        return len(seats)


def patch_fast_depth_slots():
    """FastDepth.__call__ copies the slot list with a pageable copy_ (host sync) whenever the batch changes, i.e.
    nearly every tick under load. Same copy through a pinned ring, non_blocking."""
    import serve.fast_depth as fd
    if getattr(fd.FastDepth.__call__, "_mf", False):
        return
    stock = fd.FastDepth.__call__

    @torch.inference_mode()
    def __call__(self, slots, h, cb0):
        B = len(slots)
        if h.shape[0] != B or cb0.shape[0] != B:
            raise ValueError('slots, h and cb0 must have the same batch size')
        s = self._capture(self.bucket_for(B))
        key = tuple(slots)
        if key != s['last_slots']:
            if any(not 0 <= slot < self.max_slots for slot in key):
                raise IndexError(f'slot outside 0..{self.max_slots - 1}')
            n = s['slots_idx'].shape[0]
            ring = s.get('mf_ring')
            if ring is None:
                ring = s['mf_ring'] = [torch.empty(n, dtype=torch.long).pin_memory() for _ in range(8)]
                s['mf_ev'] = [None] * 8
                s['mf_i'] = 0
            i = s['mf_i']
            s['mf_i'] = (i + 1) % 8
            if s['mf_ev'][i] is not None:
                s['mf_ev'][i].synchronize()
            buf = ring[i]
            buf[:B] = torch.as_tensor(key, dtype=torch.long)
            buf[B:] = self.max_slots
            s['slots_idx'].copy_(buf, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            s['mf_ev'][i] = ev
            s['last_slots'] = key
        s['h'][:B].copy_(h)
        s['cb0'][:B].copy_(cb0)
        s['graph'].replay()
        return s['codes'][:B].clone(), s['feedback'][:B].clone()

    __call__._mf = True
    __call__._stock = stock
    fd.FastDepth.__call__ = __call__


def patch_engine():
    """Make maya3.api build PipelinedEngine (the server constructs its engine through maya3.api.Maya3TTS)."""
    patch_fast_depth_slots()
    import maya3.api as api
    E._Seat = _PSeat            # Engine._bind builds seats through the module global
    if not (isinstance(api.Engine, type) and issubclass(api.Engine, PipelinedEngine)):   # keep a subclass (planner)
        api.Engine = PipelinedEngine
    return api
