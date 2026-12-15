"""X6a: Mimi decoder precision.

Stock: Engine loads MimiModel in fp32 and sets torch.backends.cuda.matmul.allow_tf32 = False, so the one-frame Mimi
graph (14.4 ms at 224 seats on A100) runs its matmuls in full fp32 (19.5 TFLOPS on A100 vs 156 TF32 / 312 bf16).

patch_mimi(mode), applied before the engine builds its graphs (StaticMimi bakes the flags and dtype at capture):
  tf32 : keep fp32 weights/state, allow TF32 for matmuls and convolutions while the Mimi graphs are captured
  bf16 / fp16 : cast the Mimi decoder to that dtype (state buffers follow the parameter dtype); output is cast to fp32
The backbone and depth keep their own precision (TF32 is switched back off after the Mimi capture for tf32 mode).
"""
import torch

from maya3 import engine as E

_MODE = {"mode": None}


def cast_quantizer():
    """The RVQ codebook tables stay fp32, so the summed embedding is fp32; cast it to the decoder's dtype before
    output_proj (a conv in that dtype). No-op for an fp32 decoder."""
    import torch.nn.functional as F
    import serve.fast_codec as fc
    if getattr(fc.StaticMimi._rvq, "_mf_cast", False):
        return

    def _rvq(rvq, codes):
        total = None
        for i in range(codes.shape[1]):
            e = F.embedding(codes[:, i], rvq.layers[i].codebook.embed).permute(0, 2, 1)
            total = e if total is None else total + e
        if rvq.output_proj is None:
            return total
        return rvq.output_proj(total.to(rvq.output_proj.weight.dtype))

    _rvq._mf_cast = True
    fc.StaticMimi._rvq = staticmethod(_rvq)


def patch_mimi(mode):
    if mode not in ("tf32", "bf16", "fp16"):
        raise ValueError(mode)
    _MODE["mode"] = mode
    if mode in ("bf16", "fp16"):
        cast_quantizer()
    if getattr(E.Engine._build_fast, "_mf_precision", False):
        return
    orig = E.Engine._build_fast

    def _build_fast(self):
        m = _MODE["mode"]
        if m in ("bf16", "fp16"):
            self.mimi.to({"bf16": torch.bfloat16, "fp16": torch.float16}[m])
        return orig(self)

    _build_fast._mf_precision = True
    E.Engine._build_fast = _build_fast

    # tf32: StaticMimi reads the TF32 flags at capture time (warmup), so flip them around its warmup only
    import serve.fast_codec as fc
    if mode == "tf32" and not getattr(fc.StaticMimi.warmup, "_mf_precision", False):
        ow = fc.StaticMimi.warmup

        def warmup(self, *a, **k):
            old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                return ow(self, *a, **k)
            finally:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

        warmup._mf_precision = True
        fc.StaticMimi.warmup = warmup
