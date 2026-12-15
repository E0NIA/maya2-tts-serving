"""X7a unit test: maya_fast.backbone_attn.gqa_decode vs the stock serve/fast_backbone decode kernel.

Qwen3-1.7B shapes (16 q heads, 8 KV heads, D=128, bf16), B=224 rows, KV cache (225, 8, 2048, 128) per layer.
Positions drawn like a live server (prompt 40-120 tokens + 0-400 generated frames). For several context buckets:
max |diff| vs stock, and per-call time for both (one layer; x28 for the whole backbone).
"""
import json
import sys
import types

import torch

sys.path.insert(0, "/opt/maya_fast")
import serve.fast_backbone as fb  # noqa: E402
from maya_fast.backbone_attn import gqa_decode  # noqa: E402

dev = "cuda"
B, H, KV, D, CAP = 224, 16, 8, 128, 2048
ns = types.SimpleNamespace(heads=H, kv_heads=KV, groups=H // KV, head_dim=D, scaling=D ** -0.5)
g = torch.Generator(device=dev).manual_seed(0)
kc = torch.randn(B + 1, KV, CAP, D, device=dev, dtype=torch.bfloat16, generator=g)
vc = torch.randn(B + 1, KV, CAP, D, device=dev, dtype=torch.bfloat16, generator=g)
q = torch.randn(B, H, D, device=dev, dtype=torch.bfloat16, generator=g)
slots = torch.randperm(B, device=dev, generator=g)


def tm(fn, reps=100):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / reps * 1000


res = {"gpu": torch.cuda.get_device_name(), "rows": []}
for name, lo, hi, ctx in (("short", 40, 160, 256), ("live-mix", 40, 520, 768), ("long", 400, 1400, 1536),
                          ("live-mix in 2048 bucket", 40, 520, 2048)):
    pos = torch.randint(lo, hi, (B,), device=dev, generator=g)
    o1 = torch.empty_like(q)
    o2 = torch.empty_like(q)
    fb.StaticBackbone._launch(ns, q, kc, vc, o1, slots, pos, ctx)
    gqa_decode(ns, q, kc, vc, o2, slots, pos, ctx)
    row = {"case": name, "pos": [lo, hi], "ctx_bucket": ctx,
           "max_abs": float((o1.float() - o2.float()).abs().max()),
           "stock_us": round(tm(lambda: fb.StaticBackbone._launch(ns, q, kc, vc, o1, slots, pos, ctx)), 1),
           "new_us": round(tm(lambda: gqa_decode(ns, q, kc, vc, o2, slots, pos, ctx)), 1)}
    kv_bytes = float(pos.float().add(1).sum()) * KV * D * 2 * 2
    row["new_GBps"] = round(kv_bytes / (row["new_us"] * 1e-6) / 1e9, 1)
    res["rows"].append(row)
    print(row, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
