"""X3b: sync-free prompt composition for text-only prompts (named voices, plain), the planning hot spot.

Stock scripts/s2_serve_controls.prompt_from_example = collate_v2 -> truncate_prompt_batch -> every tensor .to(dev)
(pageable copies: each one waits) -> TTSModelV2.compose_inputs, which syncs the host several times
(bool(kind == SPK).any(), audio.any(), aeos.any(), int(aeos.sum())) and recomputes the speaker anchor MLP for every
request. Under load each sync waits for small kernels queued behind the main tick: ~10 ms per request instead of 3.

prompt_from_example_fast: same collate/truncate on the CPU; the kind checks on the CPU tensors; if the truncated
prompt holds no audio / AEOS / SPK positions (named and plain voices: the prompt is cut before the target's first audio)
the embedding is composed as
    embed_text(tokens) ; index_put(span sentinels, anchor[row], accumulate=True)
with the anchor computed by the stock module from the stock dtype-converted inputs and cached per speaker input; the
stock path then adds sym_term() == 0.0, a no-op on finite values. Everything else (reference audio in the prompt)
falls back to the stock function. Tokens go up through a pinned buffer, non_blocking: no host sync anywhere.
"""
import numpy as np
import torch

_cache = {}


def _stock():
    import scripts.s2_serve_controls as S
    return getattr(S.prompt_from_example, "_stock", S.prompt_from_example)


def prompt_from_example_fast(ex, model, dev, dt, q_serve):
    from tts.data.packing_v2 import collate_v2
    from tts.model.load_s3 import truncate_prompt_batch
    from tts.model.tts_model_v2 import KIND_AUDIO, KIND_AEOS, KIND_SPK

    b = collate_v2([ex], q_choices=(q_serve,), q_rng=np.random.default_rng(0))
    kind = b["kind"][0]
    ts = int(ex.get("target_start", 0))
    a = (kind == KIND_AUDIO).nonzero().flatten()
    a = a[a >= ts]
    assert a.numel(), "prompt has no target audio position"
    a0 = int(a[0])
    pb = truncate_prompt_batch(b, a0, require_target_span=model.speaker_anchor is not None)
    k = pb["kind"]
    if bool((k == KIND_SPK).any()) or bool((k == KIND_AUDIO).any()) or bool((k == KIND_AEOS).any()):
        return _stock()(ex, model, dev, dt, q_serve)
    tokens = pb["tokens"].pin_memory().to(dev, non_blocking=True)
    emb = model.backbone.embed_text(tokens)
    if model.speaker_anchor is not None:
        rows, cols = pb["span_batch_row"], pb["span_sentinel"]
        if rows.numel():
            refs = pb["spk_refs"]
            rm = pb.get("spk_ref_mask")
            nm = pb.get("spk_null")
            key = (refs.to(dt).float().numpy().tobytes(), None if rm is None else rm.numpy().tobytes(),
                   None if nm is None else nm.numpy().tobytes())
            anchor = _cache.get(key)
            if anchor is None:     # first request of this speaker input: stock module, stock dtype conversions
                anchor = model.speaker_anchor(refs.to(dev, dtype=dt) if refs.is_floating_point() else refs.to(dev),
                                              ref_mask=None if rm is None else rm.to(dev),
                                              null_mask=None if nm is None else nm.to(dev), gen=None)
                _cache[key] = anchor
            r = rows.pin_memory().to(dev, non_blocking=True)
            c = cols.pin_memory().to(dev, non_blocking=True)
            emb = emb.index_put((r, c), anchor[r].to(emb.dtype), accumulate=True)
    return emb, a0


def patch_prompt():
    import scripts.s2_serve_controls as S
    if getattr(S.prompt_from_example, "_mf", False):
        return
    stock = S.prompt_from_example
    prompt_from_example_fast._mf = True
    prompt_from_example_fast._stock = stock
    S.prompt_from_example = prompt_from_example_fast
