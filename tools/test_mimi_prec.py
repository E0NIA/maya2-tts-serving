"""X6a test: StaticMimi one-frame decode at fp32 (stock), TF32, bf16, fp16.

Real codes: 224 saved clips (stock engine output) re-encoded with Mimi (fp32), 60 frames each. Each config decodes the
same code stream frame by frame through its own StaticMimi (stateful: conv history, overlap tails, KV ring), B=224.
Reports per config: graph replay ms per frame at B=224 (and B=64), SNR in dB vs the fp32 reference over the whole
60-frame output, worst-clip SNR, max abs sample diff. Writes a few decoded clips per config for listening.
"""
import copy
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

out_path = sys.argv[1]
audio_dir = sys.argv[2]
save_dir = sys.argv[3]
os.makedirs(save_dir, exist_ok=True)
from transformers import MimiModel  # noqa: E402
from maya3.hub import resolve  # noqa: E402
from serve.fast_codec import StaticMimi  # noqa: E402
sys.path.insert(0, "/opt/maya_fast")
from maya_fast.precision import cast_quantizer  # noqa: E402
cast_quantizer()   # no-op for fp32 (cast to its own dtype)

dev = "cuda"
B, F = 224, 60
r = resolve("maya-research/maya2-native")
base = MimiModel.from_pretrained(r["mimi_dir"]).to(dev).eval()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# ---- real codes from saved clips
wavs = sorted(glob.glob(f"{audio_dir}/*.wav"))
codes = []
with torch.inference_mode():
    for w in wavs:
        x, sr = sf.read(w, dtype="float32")
        if len(x) < F * 1920:
            continue
        c = base.encode(torch.from_numpy(x[:F * 1920])[None, None].to(dev), num_quantizers=32).audio_codes[0]  # [32, T]
        codes.append(c[:, :F])
        if len(codes) == B:
            break
codes = torch.stack(codes)   # [B, 32, F]
print("codes", tuple(codes.shape), flush=True)

res = {"gpu": torch.cuda.get_device_name(), "B": B, "frames": F, "configs": {}}
ref = None
for name in ("fp32", "tf32", "bf16", "fp16"):
    m = copy.deepcopy(base)
    if name in ("bf16", "fp16"):
        m = m.to(torch.bfloat16 if name == "bf16" else torch.float16)
    tf = name == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf
    torch.backends.cudnn.allow_tf32 = tf
    sm = StaticMimi(m, B, batch_buckets=(64, B))
    with torch.inference_mode():
        sm.warmup()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    slots = list(range(B))
    outs = []
    with torch.inference_mode():
        for s in slots:
            sm.reset(s)
        for f in range(F):
            outs.append(sm.decode(slots, codes[:, :, f]).float())
        pcm = torch.cat(outs, 1)   # [B, F*1920]
        # timing: replay at B=224 and B=64 (state keeps advancing; values irrelevant here)
        def tm(n, reps=30):
            sl = list(range(n))
            cc = codes[:n, :, 0]
            for _ in range(3):
                sm.decode(sl, cc)
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(reps):
                sm.decode(sl, cc)
            b.record()
            b.synchronize()
            return round(a.elapsed_time(b) / reps, 3)
        t224, t64 = tm(B), tm(64)
    row = {"ms_B224": t224, "ms_B64": t64}
    if ref is None:
        ref = pcm
    else:
        err = (pcm - ref)
        snr = 10 * torch.log10(ref.pow(2).sum(1) / err.pow(2).sum(1).clamp_min(1e-20))
        row.update(snr_db_median=round(float(snr.median()), 2), snr_db_min=round(float(snr.min()), 2),
                   max_abs=round(float(err.abs().max()), 5))
    for i in range(3):
        sf.write(f"{save_dir}/{name}_{i}.wav", pcm[i].cpu().numpy(), 24000)
    res["configs"][name] = row
    print(name, row, flush=True)
    del sm, m
    torch.cuda.empty_cache()
json.dump(res, open(out_path, "w"), indent=1)
