"""X8: faster depth-decoder kernels with outputs identical to the stock ones.

topk_sample_fast: same contract and SAME samples as serve/fast_depth_kernels.topk_sample. Stock finds the K-th largest
logit with a full in-register bitonic sort of the 2,048 logits of each row (tl.sort), 31 times per frame (2.0 ms at
B=224 on A100). Here the K-th largest is found EXACTLY by a 32-step bisection on order-preserving integer keys of the
float bits (count(key >= t) per step), then the identical mask, identical Philox noise and identical Gumbel argmax.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _topk_sample_fast(L, Out, Seed, Ctr, level, inv_temp, s_l, V: tl.constexpr, K: tl.constexpr,
                      GREEDY: tl.constexpr, PER_ROW: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, V)
    x = tl.load(L + row * s_l + c).to(tl.float32) * inv_temp
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)     # monotone in x
    lo = tl.min(key, 0)
    hi = tl.max(key, 0)
    for _ in range(33):          # largest t with count(key >= t) >= K; 33 steps cover the int32 range
        mid = lo + (hi - lo + 1) // 2
        cnt = tl.sum((key >= mid).to(tl.int32), 0)
        ok = cnt >= K
        lo = tl.where(ok, mid, lo)
        hi = tl.where(ok, hi, mid - 1)
    xm = tl.where(key >= lo, x, -float("inf"))
    if GREEDY:
        score = xm
    else:
        if PER_ROW:
            seed = tl.load(Seed + row)
            ctr = tl.load(Ctr + row)
            u = tl.rand(seed, (ctr * 32 + level) * V + c)
        else:
            seed = tl.load(Seed)
            u = tl.rand(seed, (row * 64 + level) * V + c)
        u = tl.maximum(u, 1e-12)
        score = xm - tl.log(-tl.log(u))
    tl.store(Out + row, tl.argmax(score, 0).to(tl.int64))


def topk_sample_fast(logits, seed_t, level, temp, top_k, greedy=False, ctr_t=None, num_warps=4):
    B, V = logits.shape
    out = torch.empty(B, device=logits.device, dtype=torch.long)
    per_row = ctr_t is not None
    _topk_sample_fast[(B,)](logits, out, seed_t, ctr_t if per_row else seed_t, level, 1.0 / temp, logits.stride(0),
                            V=V, K=top_k, GREEDY=greedy, PER_ROW=per_row, num_warps=num_warps)
    return out


def patch_topk():
    import serve.fast_depth_kernels as k
    if getattr(k.topk_sample, "_mf", False):
        return
    stock = k.topk_sample

    def topk_sample(logits, seed_t, level, temp, top_k, greedy=False, ctr_t=None):
        if logits.shape[1] & (logits.shape[1] - 1) == 0 and 1 <= top_k <= logits.shape[1]:
            return topk_sample_fast(logits, seed_t, level, temp, top_k, greedy, ctr_t)
        return stock(logits, seed_t, level, temp, top_k, greedy, ctr_t)

    topk_sample._mf = True
    topk_sample._stock = stock
    k.topk_sample = topk_sample
