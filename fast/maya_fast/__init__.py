"""Maya2-native serving speedups, applied as patches on top of the stock maya3 engine.

    MAYA_FAST=depth_attn python -m maya_fast.server <maya3.server args>

MAYA_FAST: comma list of patches (default: all). Patches:
  depth_attn : small-T Triton attention for the depth decoder (replaces SDPA/FlashAttention 128x128 tiles)
  pipeline   : launch tick k on the GPU before the host post-processes tick k-1 (hides host time)
  planner    : plan new requests (prompt build) on a planner thread + side stream (implies pipeline)
  mimi_tf32 / mimi_bf16 / mimi_fp16 : Mimi decoder precision (stock: fp32 with TF32 matmuls off)
  fastlane   : first frames of new requests from a small batch on a second stream (implies pipeline + planner)
  fastprompt : sync-free prompt composition for text-only prompts (named/plain voices), cached speaker anchor
  depth_topk : exact bisection top-k sampler for the depth decoder (identical samples, no full sort)
  bb_attn    : backbone decode attention, one program per (row, KV head), tensor cores, loop only to the real length
"""
import os

PATCHES = ("depth_attn", "pipeline", "planner", "fastprompt", "mimi_fp16", "bb_attn", "depth_topk", "fastlane")


def apply(names=None):
    names = names if names is not None else [x for x in os.environ.get("MAYA_FAST", ",".join(PATCHES)).split(",") if x]
    done = []
    for n in names:
        if n == "depth_attn":
            from maya_fast.depth_attn import patch_fast_depth
            patch_fast_depth()
        elif n == "pipeline":
            from maya_fast.pipeline import patch_engine
            patch_engine()
        elif n == "planner":       # implies pipeline
            from maya_fast.planner import patch_engine
            patch_engine()
        elif n in ("mimi_tf32", "mimi_bf16", "mimi_fp16"):
            from maya_fast.precision import patch_mimi
            patch_mimi(n.split("_")[1])
        elif n == "bb_attn":
            from maya_fast.backbone_attn import patch_backbone_attn
            patch_backbone_attn()
        elif n == "fastlane":      # implies pipeline + planner
            from maya_fast.fastlane import patch_engine
            patch_engine()
        elif n == "fastprompt":
            from maya_fast.fastprompt import patch_prompt
            patch_prompt()
        elif n == "depth_topk":
            from maya_fast.depth_kernels import patch_topk
            patch_topk()
        elif n in ("none", "stock"):
            continue
        else:
            raise ValueError(f"unknown MAYA_FAST patch {n!r}")
        done.append(n)
    return done
