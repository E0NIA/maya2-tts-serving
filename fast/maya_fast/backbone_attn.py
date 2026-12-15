"""X7a: backbone decode attention that reads each KV head once and stops at the real context length.

Stock serve/fast_backbone._decode_attn: one program per (row, query head), CUDA-core fp32 dot products, and a loop over
ALL blocks of the context bucket (masked loads past `pos`). Qwen3-1.7B has 16 query heads over 8 KV heads (GQA, G=2), so
every K/V block is loaded twice, and a row at position 150 in the 2048 bucket still runs 8 loop iterations.

_gqa_decode: one program per (row, KV head). The G query heads that share the KV head are one [16, D] tile (rows >= G
are zero padding) so QK^T and PV run on tensor cores via tl.dot; online softmax in fp32; the loop runs only over blocks
0..pos (runtime bound, read from the static `Pos` buffer, so it is CUDA-graph safe). Same inputs, same output layout,
same semantics as the stock kernel (keys 0..pos inclusive, scale 1/sqrt(D)).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_decode(Q, K, V, Out, Slots, Pos, scale,
                sq_b, sq_h, sk_s, sk_h, sk_t, so_b, so_h,
                G: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, GP: tl.constexpr):
    row = tl.program_id(0)
    kvh = tl.program_id(1)
    slot = tl.load(Slots + row)
    pos = tl.load(Pos + row)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    qmask = g[:, None] < G
    q = tl.load(Q + row * sq_b + (kvh * G + g)[:, None] * sq_h + d[None, :], mask=qmask, other=0.0)
    kbase = K + slot * sk_s + kvh * sk_h
    vbase = V + slot * sk_s + kvh * sk_h
    m = tl.full((GP,), -float("inf"), tl.float32)
    den = tl.zeros((GP,), tl.float32)
    acc = tl.zeros((GP, D), tl.float32)
    n = pos + 1
    for start in range(0, n, BLOCK):
        t = start + tl.arange(0, BLOCK)
        valid = t < n
        k = tl.load(kbase + t[:, None] * sk_t + d[None, :], mask=valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(valid[None, :], s, -float("inf"))
        bm = tl.maximum(m, tl.max(s, 1))
        w = tl.exp(s - bm[:, None])
        v = tl.load(vbase + t[:, None] * sk_t + d[None, :], mask=valid[:, None], other=0.0)
        r = tl.exp(m - bm)
        acc = acc * r[:, None] + tl.dot(w.to(v.dtype), v)
        den = den * r + tl.sum(w, 1)
        m = bm
    o = acc / den[:, None]
    tl.store(Out + row * so_b + (kvh * G + g)[:, None] * so_h + d[None, :], o.to(Out.dtype.element_ty), mask=qmask)


def gqa_decode(sb, q, kc, vc, o, slots, pos, ctx, block=64):
    """Drop-in for StaticBackbone._launch(q, kc, vc, o, slots, pos, ctx)."""
    _gqa_decode[(q.shape[0], sb.kv_heads)](q, kc, vc, o, slots, pos, sb.scaling,
                                           q.stride(0), q.stride(1), kc.stride(0), kc.stride(1), kc.stride(2),
                                           o.stride(0), o.stride(1),
                                           G=sb.groups, D=sb.head_dim, BLOCK=block, GP=16, num_warps=4)
    return o


def patch_backbone_attn():
    import serve.fast_backbone as fb
    if getattr(fb.StaticBackbone._launch, "_mf", False):
        return
    stock = fb.StaticBackbone._launch

    def _launch(self, q, kc, vc, o, slots, pos, ctx):
        if self.head_dim in (64, 128) and self.groups <= 16:
            return gqa_decode(self, q, kc, vc, o, slots, pos, ctx)
        return stock(self, q, kc, vc, o, slots, pos, ctx)

    _launch._mf = True
    _launch._stock = stock
    fb.StaticBackbone._launch = _launch
