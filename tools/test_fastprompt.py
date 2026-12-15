"""X3b equivalence + cost: fast prompt composition vs stock on 600 bench1200 requests (named voices).
max |diff| of the prompt embeddings (expect 0), how many fell back to stock, per-plan ms for both."""
import json
import sys
import time

import torch

sys.path.insert(0, "/opt/maya_fast")
from maya3.api import Maya3TTS  # noqa: E402
from maya3.engine import Request  # noqa: E402
from maya3.text import normalise_text  # noqa: E402
import scripts.s2_serve_controls as S  # noqa: E402
from maya_fast import fastprompt  # noqa: E402

tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=8, capacity=1024)
E = tts.engine
rows = [json.loads(l) for l in open("/opt/maya_data/bench1200.jsonl", encoding="utf-8")][::2]
stock = S.prompt_from_example
reqs = []
for r in rows:
    v = E.registry.get(r["voice"])
    E.prepare_voice(v)
    reqs.append(Request([normalise_text(r["text"], r["lang"])], r["lang"], v, lambda k, p: None))
res = {"n": len(reqs)}
with torch.inference_mode():
    maxd, worst = 0.0, None
    fall = 0
    for q in reqs:
        ex = (q.voice.builder or E.builder).example(E.packer, q.voice, q.pieces[0], q.lang)
        p1, n1 = stock(ex, E.model, E.device, torch.bfloat16, 32)
        fastprompt.patch_prompt()
        p2, n2 = S.prompt_from_example(ex, E.model, E.device, torch.bfloat16, 32)
        S.prompt_from_example = stock
        assert n1 == n2
        d = float((p1.to(torch.bfloat16).float() - p2.to(torch.bfloat16).float()).abs().max())
        if d > maxd:
            maxd, worst = d, q.lang
    res["max_abs_diff"] = maxd
    res["worst_lang"] = worst

    def per_plan(fn_patch):
        fn_patch()
        for q in reqs[:20]:
            E._plan(q)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for q in reqs:
            E._plan(q)
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) / len(reqs) * 1e3, 3)
    res["stock_plan_ms"] = per_plan(lambda: setattr(S, "prompt_from_example", stock))
    res["fast_plan_ms"] = per_plan(fastprompt.patch_prompt)
print(res, flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
