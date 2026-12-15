"""X8 kernel tuning: exact fast top-k sampler vs stock, and small_attn heads-per-program / warps.

B=224 rows, V=2048, K=64, temperature 0.7, per-row Philox streams (as the engine samples).
Top-k: equality of sampled codes (and greedy codes) vs stock over 31 levels x 20 draws; time per call.
Attention: time per call for the shapes the depth decoder runs (causal T=2,9,10,18,26; incremental Tk=16,32).
"""
import json
import sys

import torch

sys.path.insert(0, "/opt/maya_fast")
from serve.fast_depth_kernels import topk_sample  # noqa: E402
from maya_fast.depth_kernels import topk_sample_fast  # noqa: E402
from maya_fast import depth_attn as DA  # noqa: E402

dev = "cuda"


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
    return round(a.elapsed_time(b) / reps * 1000, 1)


res = {"gpu": torch.cuda.get_device_name()}
B, V, K = 224, 2048, 64
g = torch.Generator(device=dev).manual_seed(0)
seeds = torch.randint(1, 2 ** 30, (B,), device=dev, dtype=torch.int32, generator=g)
ctrs = torch.randint(0, 500, (B,), device=dev, dtype=torch.int32, generator=g)
same = tot = same_g = 0
for level in range(1, 32):
    for rep in range(20):
        logits = (torch.randn(B, V, device=dev, generator=g) * 3).half()
        a = topk_sample(logits, seeds, level, 0.7, K, ctr_t=ctrs)
        b = topk_sample_fast(logits, seeds, level, 0.7, K, ctr_t=ctrs)
        same += int((a == b).sum())
        tot += B
        ag = topk_sample(logits, seeds, level, 0.7, K, greedy=True, ctr_t=ctrs)
        bg = topk_sample_fast(logits, seeds, level, 0.7, K, greedy=True, ctr_t=ctrs)
        same_g += int((ag == bg).sum())
logits = (torch.randn(B, V, device=dev, generator=g) * 3).half()
res["topk"] = {"sampled_equal_pct": round(100 * same / tot, 4), "greedy_equal_pct": round(100 * same_g / tot, 4),
               "stock_us": tm(lambda: topk_sample(logits, seeds, 5, 0.7, K, ctr_t=ctrs))}
for w in (2, 4, 8, 16):
    res["topk"][f"fast_us_w{w}"] = tm(lambda: topk_sample_fast(logits, seeds, 5, 0.7, K, ctr_t=ctrs, num_warps=w))
print("topk", res["topk"], flush=True)

H, D = 16, 64
att = []
for kind, tq, tk in (("causal", 2, 2), ("causal", 9, 9), ("causal", 10, 10), ("causal", 18, 18), ("causal", 26, 26),
                     ("incr", 1, 16), ("incr", 1, 32), ("last", 1, 26)):
    qkv = torch.randn(B, tk, 3, H, D, device=dev, dtype=torch.float16)
    q = qkv[:, -tq:, 0].transpose(1, 2)
    k = qkv[:, :, 1].transpose(1, 2)
    v = qkv[:, :, 2].transpose(1, 2)
    row = {"kind": kind, "Tq": tq, "Tk": tk}
    for hpp in (1, 2, 4, 8, 16):
        row[f"hpp{hpp}_us"] = tm(lambda: DA.small_attn(q, k, v, kind == "causal", heads_per_program=hpp))
    att.append(row)
    print(row, flush=True)
res["attn"] = att
json.dump(res, open(sys.argv[1], "w"), indent=1)
