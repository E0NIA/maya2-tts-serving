"""Correctness + speed of maya_fast.depth_attn on the real model.

1. unit: small_attn vs torch SDPA for every call shape FastDepth makes (B=224, H=16, D=64, fp16):
   causal Tq == Tk = n (n = 2..9, 10, 18, 26) and Tq = 1 vs Tk = n (n = 2..32, strided KV-buffer views).
2. depth frame A/B: two FastDepth copies of the same weights, greedy, graphs captured; stock (SDPA) vs patched.
   Same h / cb0 inputs. Reports: code agreement per level, first-divergence level, feedback max |diff|, graph replay ms.
   A stock-vs-stock run of a second stock copy gives the reference agreement (graph replay is deterministic).
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/opt/maya_fast")
from maya_fast.depth_attn import small_attn, patch_fast_depth, unpatch_fast_depth  # noqa: E402

out = {"gpu": torch.cuda.get_device_name()}
dev = "cuda"
torch.manual_seed(0)


def timed(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) / reps * 1000  # us


# ------------------------------------------------------------------ 1. unit
B, H, D = 224, 16, 64
unit = []
with torch.inference_mode():
    for n in list(range(2, 10)) + [10, 18, 26]:
        qkv = torch.randn(B, n, 3, H, D, device=dev, dtype=torch.float16)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        got = small_attn(q, k, v, True)
        unit.append({"kind": "causal", "T": n, "max_abs": float((ref.float() - got.float()).abs().max()),
                     "sdpa_us": round(timed(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)), 1),
                     "small_us": round(timed(lambda: small_attn(q, k, v, True)), 1)})
        # last trunk layer: final query vs all keys
        ref = F.scaled_dot_product_attention(q[:, :, -1:], k, v)
        got = small_attn(q[:, :, -1:], k, v)
        unit.append({"kind": "last", "T": n, "max_abs": float((ref.float() - got.float()).abs().max())})
    kvb = torch.randn(B, 32, 2, H, D, device=dev, dtype=torch.float16)
    for n in range(2, 33):
        q = torch.randn(B, 1, 3, H, D, device=dev, dtype=torch.float16)[:, :, 0].transpose(1, 2)
        k = kvb[:, :n, 0].transpose(1, 2)
        v = kvb[:, :n, 1].transpose(1, 2)
        ref = F.scaled_dot_product_attention(q, k, v)
        got = small_attn(q, k, v)
        row = {"kind": "incr", "T": n, "max_abs": float((ref.float() - got.float()).abs().max())}
        if n in (2, 16, 32):
            row.update(sdpa_us=round(timed(lambda: F.scaled_dot_product_attention(q, k, v)), 1),
                       small_us=round(timed(lambda: small_attn(q, k, v)), 1))
        unit.append(row)
out["unit_max_abs"] = max(u["max_abs"] for u in unit)
out["unit"] = unit
print("unit max |diff|", out["unit_max_abs"], flush=True)
for u in unit:
    if "sdpa_us" in u:
        print(u, flush=True)

# ------------------------------------------------------------------ 2. depth frame A/B
from maya3.api import Maya3TTS  # noqa: E402
from serve.fast_depth import FastDepth  # noqa: E402

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=8, capacity=512, free_reference_depth=False)
model = tts.engine.model
BUCKETS = (1, 64, 128, 224)
mk = lambda: FastDepth(model, 224, dtype=torch.float16, batch_buckets=BUCKETS, seed=7, greedy=True, fused=True)
unpatch_fast_depth()
stock, stock2 = mk(), mk()
stock.warmup()
stock2.warmup()
patch_fast_depth()
fast = mk()
fast.warmup()
unpatch_fast_depth()

ab = {}
with torch.inference_mode():
    Dm = model.backbone.d_model
    for Bn in BUCKETS:
        slots = list(range(Bn))
        g = torch.Generator(device=dev).manual_seed(Bn)
        h = torch.randn(Bn, Dm, device=dev, dtype=torch.bfloat16, generator=g)
        cb0 = torch.randint(0, 2048, (Bn,), device=dev, generator=g)
        c1, f1 = stock(slots, h, cb0)
        c1b, _ = stock2(slots, h, cb0)
        c2, f2 = fast(slots, h, cb0)
        same = (c1 == c2)
        first = torch.where(same.all(1), torch.full((Bn,), 32, device=dev), (~same).float().argmax(1))
        row = {"frame_agree_pct": round(100 * same.all(1).float().mean().item(), 2),
               "code_agree_pct": round(100 * same.float().mean().item(), 3),
               "first_div_level": {int(k): int(v) for k, v in zip(*np.unique(first.cpu().numpy(), return_counts=True))},
               "stock_vs_stock_frame_agree_pct": round(100 * (c1 == c1b).all(1).float().mean().item(), 2),
               "feedback_max_abs_when_codes_equal": float((f1 - f2)[same.all(1)].abs().max()) if same.all(1).any() else None,
               "stock_ms": round(timed(lambda: stock(slots, h, cb0), 20) / 1000, 3),
               "fast_ms": round(timed(lambda: fast(slots, h, cb0), 20) / 1000, 3)}
        ab[Bn] = row
        print("AB", Bn, row, flush=True)
out["depth_ab"] = ab
json.dump(out, open(sys.argv[1], "w"), indent=1)
