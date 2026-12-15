"""Where does Engine._plan spend its ~10 ms per request? cProfile over 300 bench1200 requests (named voices,
normalised text), plus a manual split of the main sub-steps."""
import cProfile
import io
import json
import pstats
import sys
import time

import torch

from maya3.api import Maya3TTS
from maya3.engine import Request
from maya3.text import normalise_text

out = sys.argv[1]
tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=8, capacity=1024)
E = tts.engine
S = E.S
rows = [json.loads(l) for l in open("/opt/maya_data/bench1200.jsonl", encoding="utf-8")][:300]
reqs = []
for r in rows:
    v = E.registry.get(r["voice"])
    E.prepare_voice(v)
    reqs.append(Request([normalise_text(r["text"], r["lang"])], r["lang"], v, lambda k, p: None))
with torch.inference_mode():
    for q in reqs[:20]:
        E._plan(q)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for q in reqs:
        E._plan(q)
    torch.cuda.synchronize()
    per = (time.perf_counter() - t0) / len(reqs) * 1e3
    # manual split
    split = {"example": 0.0, "collate+truncate+to": 0.0, "compose_inputs": 0.0, "priors+guards": 0.0}
    from tts.data.packing_v2 import collate_v2
    from tts.model.load_s3 import truncate_prompt_batch
    import numpy as np
    for q in reqs:
        voice = q.voice
        builder = voice.builder or E.builder
        a = time.perf_counter()
        ex = builder.example(E.packer, voice, q.pieces[0], q.lang)
        b = time.perf_counter()
        bt = collate_v2([ex], q_choices=(32,), q_rng=np.random.default_rng(0))
        kind = bt["kind"][0]
        ts = int(ex.get("target_start", 0))
        aa = (kind == S.KIND_AUDIO).nonzero().flatten() if hasattr(S, "KIND_AUDIO") else None
        c = time.perf_counter()
        prompt, n = S.prompt_from_example(ex, E.model, E.device, torch.bfloat16, 32)
        torch.cuda.synchronize()
        d = time.perf_counter()
        ef, er = S.expected_frames(E.prior, q.lang, len(q.pieces[0]))
        E.dur.cap_frames(q.pieces[0], q.lang, E.cfg.guards.dur_k, E.cfg.guards.dur_margin_s)
        import maya3.guards as G
        G.suspend_windows_v2(q.pieces[0], q.lang, E.dur)
        e = time.perf_counter()
        split["example"] += (b - a) * 1e3
        split["collate+truncate+to"] += (c - b) * 1e3
        split["compose_inputs"] += (d - c) * 1e3   # prompt_from_example = collate + truncate + .to + compose
        split["priors+guards"] += (e - d) * 1e3
    split = {k: round(v / len(reqs), 3) for k, v in split.items()}
    pr = cProfile.Profile()
    pr.enable()
    for q in reqs[:150]:
        E._plan(q)
    torch.cuda.synchronize()
    pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(40)
res = {"gpu": torch.cuda.get_device_name(), "plan_ms_per_request": round(per, 3), "split_ms": split,
       "cprofile_top": s.getvalue()[-9000:]}
print(json.dumps({k: res[k] for k in ("plan_ms_per_request", "split_ms")}), flush=True)
print(res["cprofile_top"], flush=True)
json.dump(res, open(out, "w"), indent=1)
