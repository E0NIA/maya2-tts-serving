"""Small-T attention for the Maya depth decoder.

The depth decoder attends over at most 32 positions (head dim 64). torch SDPA routes these calls to FlashAttention with
128x128 tiles, so almost the whole tile is padding: 124 calls per frame cost 17.5 ms at B=224 on A100.

small_attn(q, k, v, is_causal) has the same semantics as F.scaled_dot_product_attention for every call FastDepth makes:
  * q, k, v: [B, H, T, D] views (any strides, last dim contiguous), fp16/bf16, Tk <= 32, D = 64;
  * mask = bottom-right causal (key j visible to query i iff j <= i + Tk - Tq). For the calls FastDepth makes this equals
    SDPA exactly: is_causal=True only with Tq == Tk (bottom-right == top-left), and every Tq == 1 call (incremental
    levels and the last trunk layer) sees all keys, which is what SDPA without a mask does;
  * scale 1/sqrt(D); softmax in fp32; P rounded to the input dtype before P@V (as the flash kernel does).
One program per (row, head). Output is allocated as [B, Tq, H, D] and returned as a [B, H, Tq, D] view, so the caller's
a.transpose(1, 2).reshape(B, T, H*D) needs no copy.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _small_attn(Q, K, V, O, H, TQ, TK, scale,
                sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, soh, sot,
                BQ: tl.constexpr, BK: tl.constexpr, D: tl.constexpr, HPP: tl.constexpr):
    pid = tl.program_id(0)
    iq = tl.arange(0, BQ)
    jk = tl.arange(0, BK)
    d = tl.arange(0, D)
    for hh in tl.static_range(HPP):
        g = pid * HPP + hh
        b = g // H
        h = g % H
        q = tl.load(Q + b * sqb + h * sqh + iq[:, None] * sqt + d[None, :], mask=iq[:, None] < TQ, other=0.0)
        k = tl.load(K + b * skb + h * skh + jk[:, None] * skt + d[None, :], mask=jk[:, None] < TK, other=0.0)
        v = tl.load(V + b * svb + h * svh + jk[:, None] * svt + d[None, :], mask=jk[:, None] < TK, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        ok = (jk[None, :] <= iq[:, None] + (TK - TQ)) & (jk[None, :] < TK)
        s = tl.where(ok, s, -float("inf"))
        m = tl.max(s, 1)
        p = tl.exp(s - m[:, None])
        l = tl.sum(p, 1)
        o = tl.dot(p.to(v.dtype), v) / l[:, None]
        tl.store(O + b * sob + h * soh + iq[:, None] * sot + d[None, :], o.to(O.dtype.element_ty), mask=iq[:, None] < TQ)


def small_attn(q, k, v, is_causal=False, heads_per_program=4):
    B, H, TQ, D = q.shape
    TK = k.shape[2]
    if D != 64 or TK > 32 or TQ > 32 or q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError(f"small_attn: unsupported shape q{tuple(q.shape)} k{tuple(k.shape)}")
    if is_causal and TQ != TK:
        raise ValueError("small_attn: is_causal needs Tq == Tk (SDPA's top-left mask otherwise differs)")
    out = torch.empty(B, TQ, H, D, device=q.device, dtype=q.dtype)
    o = out.transpose(1, 2)
    hpp = heads_per_program if (B * H) % heads_per_program == 0 else 1
    _small_attn[(B * H // hpp,)](q, k, v, o, H, TQ, TK, 1.0 / math.sqrt(D),
                                 q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
                                 v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
                                 BQ=16 if TQ <= 16 else 32, BK=16 if TK <= 16 else 32, D=D, HPP=hpp, num_warps=4)
    return o


class _FShim:
    """Stand-in for `torch.nn.functional` inside serve.fast_depth: only scaled_dot_product_attention changes."""

    def __init__(self, F):
        self._F = F

    def __getattr__(self, name):
        return getattr(self._F, name)

    def scaled_dot_product_attention(self, q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if attn_mask is None and dropout_p == 0.0 and scale is None and not kw and q.shape[-1] == 64 \
                and k.shape[2] <= 32 and q.shape[2] <= 32 and (not is_causal or q.shape[2] == k.shape[2]):
            return small_attn(q, k, v, is_causal)
        return self._F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                                                    is_causal=is_causal, scale=scale, **kw)


def patch_fast_depth():
    """Route FastDepth's attention through small_attn. Must run before FastDepth graphs are captured."""
    import serve.fast_depth as fd
    if not isinstance(fd.F, _FShim):
        fd.F = _FShim(fd.F)
    return fd


def unpatch_fast_depth():
    import serve.fast_depth as fd
    if isinstance(fd.F, _FShim):
        fd.F = fd.F._F
