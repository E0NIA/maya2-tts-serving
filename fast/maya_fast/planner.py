"""X3: build new requests' prompts off the engine's critical path.

Stock Engine._admit calls _plan(req) inline for every admitted request: text packing, collate, prompt embedding on the
GPU (compose_inputs, which also syncs the host several times). At 224 seats this is ~7 ms of host time per tick during
which the GPU waits (pipelined or not, admission happens before tick k is launched).

PlannedEngine (on top of PipelinedEngine) runs a planner thread that plans the requests at the head of the pending
queue ahead of time, on its own CUDA stream, and leaves the result on the request; _admit then only binds the seat.
The planner mostly runs while the engine thread waits on the GPU (event.synchronize releases the GIL).
Same plan, same numbers: the planner calls the stock Engine._plan unchanged; only where and when it runs differs.
Cross-stream safety: the main stream waits on the planner's event before using the prompt, and the prompt tensors are
record_stream()'d on the main stream so the allocator cannot hand their memory to the planner before the copy runs.
"""
import collections
import threading
import time

import torch

from maya3 import engine as E
from maya_fast.pipeline import PipelinedEngine


class PlannedEngine(PipelinedEngine):
    PLAN_AHEAD = 24          # requests at the head of the queue to keep planned

    def start(self):
        if self._thread is None:
            if not self.warm:
                self.warmup()
            self._plan_stream = torch.cuda.Stream(device=self.device)
            self._plan_ms = collections.deque(maxlen=5000)         # inline plans (planner missed)
            self._plan_ms_ahead = collections.deque(maxlen=5000)   # planner-thread plans
            self._plan_wake = threading.Event()
            self._planner = threading.Thread(target=self._planner_loop, name="maya3-planner", daemon=True)
            self._planner.start()
        return super().start()

    def submit(self, *a, **k):
        req = super().submit(*a, **k)
        wake = getattr(self, "_plan_wake", None)
        if wake is not None:
            wake.set()
        return req

    def _planner_loop(self):
        with torch.inference_mode():
            while not self._stop:
                self._plan_wake.wait(0.005)
                self._plan_wake.clear()
                with self._cv:
                    head = [r for r in list(self._pending)[:self.PLAN_AHEAD] if not r.cancelled]
                for req in head:
                    k = req.k
                    got = getattr(req, "_mf_plan", None)
                    if got is not None and got[0] == k:
                        continue
                    try:
                        t0 = time.perf_counter()
                        with torch.cuda.stream(self._plan_stream):
                            plan = E.Engine._plan(self, req)
                            evt = torch.cuda.Event()
                            evt.record(self._plan_stream)
                        req._mf_plan = (k, plan, evt)
                        self._plan_ms_ahead.append((time.perf_counter() - t0) * 1e3)
                    except Exception as exc:  # let the engine thread plan it and report the error as stock does
                        req._mf_plan = (k, exc, None)

    def _plan(self, req):
        got = getattr(req, "_mf_plan", None)
        if self._pipe is False or not hasattr(self, "_plan_stream"):
            return super()._plan(req)       # warmup: stock path
        if got is None or got[0] != req.k or got[2] is None:
            # not planned yet: plan inline, but on the side stream, so its host syncs (pageable .to(), bool(any))
            # wait only for this small side work, not for the tick in flight on the main stream
            self.stats["plan_inline"] = self.stats.get("plan_inline", 0) + 1
            t0 = time.perf_counter()
            with torch.cuda.stream(self._plan_stream):
                plan = super()._plan(req)
                evt = torch.cuda.Event()
                evt.record(self._plan_stream)
            self._plan_ms.append((time.perf_counter() - t0) * 1e3)
            got = (req.k, plan, evt)
        else:
            self.stats["plan_ahead"] = self.stats.get("plan_ahead", 0) + 1
        _, plan, evt = got
        req._mf_plan = None
        main = torch.cuda.current_stream(self.device)
        main.wait_event(evt)
        prompt = plan[0]
        prompt.record_stream(main)
        v = req.voice
        if getattr(v, "kv", None) is not None:   # prefix KV may have been built by the planner (first use of a voice)
            for kk, vv in v.kv:
                kk.record_stream(main)
                vv.record_stream(main)
        return plan


def patch_engine():
    from maya_fast.pipeline import _PSeat, patch_fast_depth_slots
    patch_fast_depth_slots()
    import maya3.api as api
    E._Seat = _PSeat
    api.Engine = PlannedEngine
    return api
