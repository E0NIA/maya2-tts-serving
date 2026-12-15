"""Profile the stock maya3 engine on one GPU (in-process, no server).

A. components in isolation: each hot graph replayed at B in {1, 64, 128, 224}, timed with CUDA events
   (backbone decode step at a typical context, cb0 sampler (eager), depth graph, Mimi graph).
B. live loop: the real Engine thread, 224 requests always in flight (bench1200, named voices, normalised text,
   submitted from a separate driver thread), every stage wrapped in CUDA events. Per tick:
   wall, GPU busy (sum of stage GPU times), GPU idle = wall - busy, host phases (admit / post).
C. kernel view: torch.profiler over eager depth / backbone bodies at B=224: kernel count and top kernels.

    python profile_engine.py <out.json> [--seats 224] [--capacity 2048] [--live-s 90]
"""
import argparse
import collections
import json
import queue
import random
import threading
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seats", type=int, default=224)
ap.add_argument("--capacity", type=int, default=2048)
ap.add_argument("--live-s", type=float, default=90)
ap.add_argument("--texts", default="/opt/maya_data/bench1200.jsonl")
ap.add_argument("--ctx", type=int, default=200, help="context length for the isolated backbone step")
A = ap.parse_args()

import os  # noqa: E402
import sys  # noqa: E402
FAST = os.environ.get("PROFILE_FAST", "")
if FAST:   # maya_fast patches, applied before the engine is built (graphs are captured with them)
    sys.path.insert(0, "/opt/maya_fast")
    import maya_fast  # noqa: E402
    maya_fast.apply([x for x in FAST.split(",") if x])
from maya3.api import Maya3TTS  # noqa: E402
from maya3.text import normalise_text  # noqa: E402

q = lambda x, p: round(float(np.quantile(x, p)), 3) if len(x) else None
summ = lambda x: {"n": len(x), "mean": round(float(np.mean(x)), 3) if len(x) else None, "p50": q(x, .5), "p90": q(x, .9),
                  "p99": q(x, .99)}
res = {"gpu": torch.cuda.get_device_name(), "seats": A.seats, "capacity": A.capacity, "fast": FAST or "stock"}

t0 = time.time()
tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=A.seats, capacity=A.capacity)
E = tts.engine
res["load_s"] = round(time.time() - t0, 1)
t0 = time.time()
if not E.warm:          # Maya3TTS.from_pretrained already warms up and starts the engine thread
    E.warmup()
res["warmup_s"] = round(time.time() - t0, 1)
res["engine_thread_running"] = E._thread is not None
res["engine_class"] = type(E).__name__
res["mimi_dtype"] = str(next(E.mimi.parameters()).dtype)
res["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
res["tf32_cudnn"] = torch.backends.cudnn.allow_tf32
dev = E.device
torch.cuda.synchronize()


def timed(fn, reps=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return round(float(np.median(ts)), 3)


_im = torch.inference_mode()
_im.__enter__()
# ---------------------------------------------------------------- A. components
comp = {}
D = E.model.backbone.d_model
for B in (1, 64, 128, 224):
    if B > A.seats:
        continue
    slots = list(range(B))
    idx = torch.tensor(slots, device=dev)
    x = torch.randn(B, D, device=dev, dtype=torch.bfloat16) * 0.1

    def bb():
        for s in slots:
            E.backbone.lengths_cpu[s] = A.ctx
        E.backbone.lengths[idx] = A.ctx
        E.backbone.step(slots, x)
    h = E.backbone.step(slots, x)
    cb0 = torch.randint(0, 2000, (B,), device=dev)
    codes = torch.randint(0, 2000, (B, 32), device=dev)
    row = {"backbone_ms": timed(bb), "cb0_ms": timed(lambda: E._cb0(h, idx)),
           "depth_ms": timed(lambda: E.depth(slots, h, cb0)), "mimi_ms": timed(lambda: E.codec.decode(slots, codes))}
    row["sum_ms"] = round(sum(row.values()), 3)
    comp[B] = row
    for s in slots:
        E.backbone.free(s)
    print("A", B, row, flush=True)
res["components"] = comp

# ---------------------------------------------------------------- C. kernel view (eager bodies, B=224)
try:
    from torch.profiler import profile, ProfilerActivity
    B = min(224, A.seats)
    s = E.depth._capture(E.depth.bucket_for(B))
    kv = {}
    bbk = E.backbone._bucket(E.backbone.batch_buckets, B, "batch")
    cbk = E.backbone._bucket(E.backbone.ctx_buckets, A.ctx + 8, "context")
    g = E.backbone.graphs.get((bbk, cbk)) or E.backbone._capture(bbk, cbk)
    g.slots[:B].copy_(torch.arange(B, device=dev))
    g.real[:B] = 1
    g.x.normal_().mul_(0.1)

    def bb_eager():
        E.backbone.lengths[:B] = A.ctx
        return E.backbone._forward(g.slots, g.x, g.real, cbk, g.offset)
    mb = E.codec._buckets.get(E.codec.batch_buckets[-1]) or E.codec._capture(E.codec.batch_buckets[-1])
    mb.codes.random_(0, 2000)
    for name, fn in (("depth", lambda: E.depth._fn(s["slots_idx"], s["h"], s["cb0"])),
                     ("backbone", bb_eager),
                     ("mimi", lambda: E.codec._forward(mb.slots, mb.codes))):
        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            fn()
            torch.cuda.synchronize()
        prof.export_chrome_trace("/tmp/trace.json")
        evs = [e for e in json.load(open("/tmp/trace.json"))["traceEvents"] if e.get("cat") == "kernel"]
        by = collections.defaultdict(lambda: [0, 0.0])
        for e in evs:
            k = e["name"][:90]
            by[k][0] += 1
            by[k][1] += e.get("dur", 0) / 1000
        span = (max(e["ts"] + e.get("dur", 0) for e in evs) - min(e["ts"] for e in evs)) / 1000 if evs else 0
        top = sorted(by.items(), key=lambda kv_: -kv_[1][1])[:25]
        kv[name] = {"kernels": len(evs), "kernel_ms_sum": round(sum(v[1] for v in by.values()), 3),
                    "span_ms": round(span, 3), "graph_replay_ms": comp.get(B, {}).get(f"{name}_ms"),
                    "top": [{"k": k, "n": n, "ms": round(t, 3)} for k, (n, t) in top]}
        print("C", name, kv[name]["kernels"], kv[name]["kernel_ms_sum"], kv[name]["span_ms"], flush=True)
    res["kernels"] = kv
except Exception as exc:  # the kernel view is optional
    import traceback
    traceback.print_exc()
    res["kernels_error"] = repr(exc)

_im.__exit__(None, None, None)

# ---------------------------------------------------------------- B. live loop
recs = []            # per tick
cur = {"ev": []}


def wrap(obj, name, label):
    f = getattr(obj, name)

    def g(*a, **k):
        s_, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_.record()
        out = f(*a, **k)
        e_.record()
        cur["ev"].append((label, s_, e_))
        return out
    setattr(obj, name, g)


wrap(E.backbone, "step", "backbone")
wrap(E.backbone, "step_mixed", "backbone_mixed")
wrap(E, "_cb0", "cb0")
wrap(E.codec, "decode", "mimi")


class _Timed:
    """Proxy for FastDepth: E.depth(...) goes through type(E.depth).__call__, so wrap by proxy."""
    def __init__(self, inner):
        self.__dict__["_inner"] = inner

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def __setattr__(self, k, v):
        setattr(self._inner, k, v)

    def __call__(self, *a, **k):
        s_, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_.record()
        out = self._inner(*a, **k)
        e_.record()
        cur["ev"].append(("depth", s_, e_))
        return out


E.depth = _Timed(E.depth)
tick = E._tick


prev_ev = []


def tick_w():
    global prev_ev
    cur["ev"] = []
    t = time.perf_counter()
    tick()
    wall = (time.perf_counter() - t) * 1e3
    ph = dict(E.phase_ms)
    st = {}
    # stock _tick syncs its own events; the pipelined tick syncs the PREVIOUS tick's, so resolve those one tick late
    evs = prev_ev if hasattr(E, "_inflight") else cur["ev"]
    for label, a, b in evs:
        b.synchronize()
        st[label] = st.get(label, 0.0) + a.elapsed_time(b)
    prev_ev = cur["ev"]
    recs.append({"wall": wall, "B": ph.get("batch", 0), "prefill_rows": ph.get("prefill_rows", 0),
                 "admit": ph.get("admit"), "host_post": ph.get("host", ph.get("wait_post")), "launch": ph.get("launch"),
                 "stages": st})


E._tick = tick_w

rows = [json.loads(l) for l in open(A.texts, encoding="utf-8") if l.strip()]
rng = random.Random(0)
rng.shuffle(rows)
jobs = queue.Queue()
done_q = queue.Queue()
stats = {"submitted": 0, "ended": 0, "ttfa": [], "errors": 0}


def make_cb(t_sub):
    first = [None]

    def cb(kind, payload):
        if kind == "audio" and first[0] is None:
            first[0] = time.perf_counter()
            stats["ttfa"].append((first[0] - t_sub) * 1e3)
        elif kind in ("end", "error"):
            if kind == "error":
                stats["errors"] += 1
            done_q.put(1)
    return cb


stop_at = [None]


def driver():
    k = 0
    while True:
        if stop_at[0] is not None and time.perf_counter() > stop_at[0]:
            return
        r = rows[k % len(rows)]
        k += 1
        text = normalise_text(r["text"], r["lang"])
        E.submit(text, r["lang"], voice=r.get("voice") or "plain", on_event=make_cb(time.perf_counter()))
        stats["submitted"] += 1
        done_q.get()


E.start()
time.sleep(1)
recs.clear()
t_start = time.perf_counter()
stop_at[0] = t_start + A.live_s
threads = [threading.Thread(target=driver, daemon=True) for _ in range(A.seats)]
for i, th in enumerate(threads):
    th.start()
    time.sleep(10.0 / A.seats)   # 10 s ramp
while time.perf_counter() < stop_at[0]:
    time.sleep(1)
E.close()

full = [r for r in recs if r["B"] >= 0.9 * A.seats]
rule = ">=90% seats"
if len(full) < 50:   # never reached full load: report every non-empty tick instead
    full = [r for r in recs if r["B"] > 0]
    rule = "all ticks (never reached 90% seats)"
res["live"] = {"seconds": A.live_s, "ticks": len(recs), "ticks_full": len(full), "submitted": stats["submitted"],
               "errors": stats["errors"], "ttfa_ms": summ(stats["ttfa"][len(stats["ttfa"]) // 5:])}
res["live"]["full_load_rule"] = rule
if full:
    stages = sorted({k for r in full for k in r["stages"]})
    busy = [sum(r["stages"].values()) for r in full]
    wall = [r["wall"] for r in full]
    res["live"]["full_load"] = {
        "B": summ([r["B"] for r in full]), "wall_ms": summ(wall), "gpu_busy_ms": summ(busy),
        "gpu_idle_ms": summ([w - b for w, b in zip(wall, busy)]),
        "admit_host_ms": summ([r["admit"] or 0 for r in full]), "post_host_ms": summ([r["host_post"] or 0 for r in full]),
        "launch_host_ms": summ([r["launch"] or 0 for r in full]),
        "prefill_rows": summ([r["prefill_rows"] for r in full]),
        "stage_ms": {k: summ([r["stages"].get(k, 0.0) for r in full]) for k in stages}}
res["live"]["engine_stats"] = {k: v for k, v in E.stats.items() if isinstance(v, (int, float))}
if hasattr(E, "lane_stats"):
    res["live"]["lane_stats"] = dict(E.lane_stats)
for name in ("_plan_ms", "_plan_ms_ahead"):
    if hasattr(E, name):
        res["live"][name.strip("_")] = summ(list(getattr(E, name)))
print(json.dumps(res["live"], indent=1), flush=True)
json.dump(res, open(A.out, "w"), indent=1)

sys.stdout.flush()
os._exit(0)   # do not hang on CUDA/thread teardown at interpreter exit
