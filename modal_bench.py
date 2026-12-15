"""Maya2-native (maya3 engine) serving benchmark on Modal: A100 80 GB by default, any GPU via MAYA_GPU.

Entry points (see README.md and docs/BENCH.md):
  modal run modal_bench.py::download                                   # weights, Mimi, ECAPA -> volume "maya2"
  modal run modal_bench.py::main --label X [--fast "stock;depth_attn,mimi_fp16"] [--textset bench1200]
        stock maya3.server (and maya_fast-patched servers, one after another in the SAME container) under the
        upstream closed-loop WebSocket load client; saves every clip + manifest to /vol/audio/<label>_<engine>/
  modal run modal_bench.py::score --dirs /vol/audio/<tag>/lanes224     # CER with facebook/mms-1b-all (12 languages)
  modal run modal_bench.py::score_qwen --dirs ...                      # CER with Qwen3-ASR-1.7B (en, hi)
  modal run modal_bench.py::prof --label X [--fast ...]                # in-process per-stage / per-kernel profile
  modal run modal_bench.py::tool --script test_bb_attn.py              # any tools/<script> on the GPU
  MAYA_GPU=H100 modal run ...                                          # pick the GPU

Steady-state TTFA = requests sent after ramp + warm and before the end of the window (no ramp, no drain).
"""
import json
import os
import subprocess
import sys
import time

import modal

GPU = os.environ.get("MAYA_GPU", "A100-80GB")
HERE = os.path.dirname(os.path.abspath(__file__))
VOL = modal.Volume.from_name("maya2", create_if_missing=True)
HF = "/vol/hf"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "git", "libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .add_local_dir(os.path.join(HERE, "upstream"), "/opt/maya3", copy=True,
                   ignore=[".git", "**/__pycache__"])
    .run_commands("cd /opt/maya3 && pip install -e '.[server]' --extra-index-url https://download.pytorch.org/whl/cu128")
    .env({"HF_HOME": HF, "TRITON_CACHE_DIR": "/vol/triton", "PYTHONUNBUFFERED": "1"})
    .pip_install("rapidfuzz")
    .add_local_dir(os.path.join(HERE, "patches"), "/opt/maya_patches")
    .add_local_dir(os.path.join(HERE, "tools"), "/opt/maya_tools")
    .add_local_dir(os.path.join(HERE, "data"), "/opt/maya_data", ignore=["fleurs"])
    .add_local_dir(os.path.join(HERE, "fast"), "/opt/maya_fast", ignore=["**/__pycache__"])
)
app = modal.App("maya2-bench", image=image)

CKPT = "maya-research/maya2-native"


@app.function(volumes={"/vol": VOL}, timeout=3600, cpu=4)
def download():
    from huggingface_hub import snapshot_download
    for rid in (CKPT, "kyutai/mimi", "speechbrain/spkrec-ecapa-voxceleb"):
        p = snapshot_download(rid, ignore_patterns=["*.mp4", "*.png", "samples/*"])
        print(rid, p, flush=True)
    VOL.commit()


def _texts(path, textset):
    """bench1200 (default): data/bench1200.jsonl, 100 texts x 12 languages, named voice per row.
    repo38: the 38 texts of maya3/tests/data_backstop_cuts.json (plain voice)."""
    if textset != "repo38":   # any data/<textset>.jsonl (bench1200, bench_enhi1000, ...)
        import shutil
        shutil.copy(f"/opt/maya_data/{textset}.jsonl", path)
        return sum(1 for _ in open(path, encoding="utf-8"))
    src = json.load(open("/opt/maya3/maya3/tests/data_backstop_cuts.json", encoding="utf-8"))
    with open(path, "w", encoding="utf-8") as f:
        for r in src:
            f.write(json.dumps({"id": r["id"], "text": r["text"], "lang": r["lang"]}, ensure_ascii=False) + "\n")
    return len(src)


def _pct(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    at = lambda p: round(xs[min(len(xs) - 1, int(p * len(xs)))], 1)
    return {"n": len(xs), "p50": at(.5), "p90": at(.9), "p99": at(.99), "max": round(xs[-1], 1)}


def _wait_ready(port, proc, timeout=900):
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode}")
        try:
            h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read())
            if h.get("ready") or h.get("engine", {}).get("ready"):
                return h, time.time() - t0
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError("server not ready")


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=3 * 3600, cpu=16, memory=65536)
def bench(lanes="224", seats=224, capacity=2048, duration=240.0, ramp=10.0, warm=20.0, voice="",
          extra="", label="upstream", busy_frac=None, patch="", textset="bench1200", binary=False, fast="", langs=""):
    import urllib.request
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if patch:
        subprocess.run([sys.executable, f"/opt/maya_patches/{patch}"], check=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.sm", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu, flush=True)
    ntexts = _texts("/tmp/texts.jsonl", textset)
    port = 8080
    results = {"gpu": gpu, "label": label, "seats": seats, "capacity": capacity, "textset": textset, "ntexts": ntexts,
               "langs": langs or "all",
               "frames": "binary" if binary else "base64", "duration": duration, "ramp": ramp, "warm": warm,
               "engines": [], "runs": []}
    # fast: ";"-separated engine configs run back-to-back in THIS container (A/B). "" or "stock" = the stock server;
    # anything else = maya_fast patches (comma list, "all" = every patch) on top of the stock server.
    for spec in (fast.split(";") if fast else ["stock"]):
        # spec = "<patches>" or "<patches>|<extra server flags for this engine only>"
        eng, _, eng_extra = spec.partition("|")
        eng = eng.strip() or "stock"
        e_env = dict(env)
        if eng != "stock":
            e_env["PYTHONPATH"] = "/opt/maya_fast"
            if eng != "all":
                e_env["MAYA_FAST"] = eng
        cmd = [sys.executable, "-m", "maya3.server" if eng == "stock" else "maya_fast.server", "--ckpt", CKPT,
               "--port", str(port), "--max-seats", str(seats), "--capacity", str(capacity), "--log-level", "WARNING"]
        if busy_frac is not None:
            cmd += ["--busy-frac", str(busy_frac)]
        cmd += [x for x in extra.split() if x] + [x for x in eng_extra.split() if x]
        tag = label if eng == "stock" and not fast else f"{label}_{eng.replace(',', '+')}"
        if eng_extra.strip():
            tag += "_" + "".join(ch for ch in eng_extra if ch.isalnum())
        results["engines"].append({"engine": eng, "tag": tag, "server_cmd": " ".join(cmd[1:])})
        log = open(f"/tmp/server_{tag}.log", "w")
        proc = subprocess.Popen(cmd, env=e_env, stdout=log, stderr=subprocess.STDOUT, cwd="/opt/maya3")
        try:
          try:
            h, t = _wait_ready(port, proc)
            print(f"[{eng}] ready in {t:.0f}s", flush=True)
            for n in [int(x) for x in str(lanes).split(",")]:
                out = f"/tmp/load_{tag}_{n}.json"
                save = f"/vol/audio/{tag}/lanes{n}"
                lc = [sys.executable, "/opt/maya_tools/load_ws_save.py", "--save-dir", save, "--url",
                      f"ws://127.0.0.1:{port}/v1/tts/stream", "--texts", "/tmp/texts.jsonl", "--lanes", str(n),
                      "--duration", str(duration), "--ramp-s", str(ramp), "--per-request", "--out", out, "--seed", "1"] \
                    + (["--binary"] if binary else [])
                if voice:
                    lc += ["--voice", voice]
                if langs:   # load_ws's own filter, e.g. "en,hi"
                    lc += ["--langs", langs]
                subprocess.run(lc, env=env, cwd="/opt/maya3", check=True, stdout=subprocess.DEVNULL)
                s = json.load(open(out))
                pr = s.pop("per_request")
                lo, hi = ramp + warm, duration
                steady = [r for r in pr if r["status"] == "ok" and lo <= r["sent_s"] <= hi]
                eh = s["health_after"].get("engine", s["health_after"])
                row = {"engine": eng, "tag": tag, "lanes": n, "requests": s["requests"], "completed": s["completed"],
                       "errors": s["errors"], "audio_s_per_s": s["audio_s_per_s"], "stalls": s["stalls"],
                       "ttfa_all": s["ttfa_ms"], "ttfa_steady": _pct(r["ttfa_ms"] for r in steady),
                       "server_ttfa_steady": _pct(r.get("server_ttfa_ms") for r in steady),
                       "rtf": s["rtf"], "rtf_steady": _pct(r["rtf"] for r in steady), "audio_s": s["audio_s"],
                       "underrun": s.get("underrun"), "max_gap_ms": s.get("max_gap_ms"),
                       "underrun_steady_dry_ms": _pct(r.get("dry_ms") for r in steady),
                       "tick_ms_p50": eh.get("tick_ms_p50"), "tick_ms_p99": eh.get("tick_ms_p99"),
                       "audio_dir": save}
                VOL.commit()
                results["runs"].append(row)
                print(json.dumps(row), flush=True)
          except Exception as exc:   # one broken engine config must not lose the others' results
            import traceback
            results["runs"].append({"engine": eng, "tag": tag, "failed": f"{type(exc).__name__}: {exc}",
                                    "trace": traceback.format_exc()[-1500:]})
            print(f"[{eng}] FAILED: {exc}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except Exception:
                proc.kill()
            log.close()
            results.setdefault("server_log_tail", {})[tag] = open(f"/tmp/server_{tag}.log").read()[-3000:]
            time.sleep(5)
    return results


MMS_LANG = {"as": "asm", "bn": "ben", "en": "eng", "gu": "guj", "hi": "hin", "kn": "kan", "ml": "mal", "mr": "mar",
            "or": "ory", "pa": "pan", "ta": "tam", "te": "tel"}


def _norm_ref(text, lang):
    import re
    import unicodedata
    from maya3.text import normalise_text
    t = normalise_text(text, lang)
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)
    return " ".join(t.lower().split())


def _norm_hyp(t):
    import unicodedata
    t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)
    return " ".join(t.lower().split())


@app.function(gpu="L4", volumes={"/vol": VOL}, timeout=3600, cpu=8, memory=32768)
def cer(audio_dir: str, limit: int = 0, seed: int = 0, unique: bool = True):
    """CER of saved wavs with facebook/mms-1b-all (one CTC model, per-language adapters, all 12 languages).
    CER = Levenshtein over characters with spaces removed / reference length; reference = the server's own
    normaliser output with [tags] and punctuation removed."""
    import collections
    import random
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from rapidfuzz.distance import Levenshtein
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    VOL.reload()
    rows = [json.loads(l) for l in open(f"{audio_dir}/manifest.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r["wav"] and r["status"] == "ok"]
    if unique:   # one clip per text (the first served), so every text counts once
        first = {}
        for r in sorted(rows, key=lambda r: r["sent_s"] or 0):
            first.setdefault(r["id"], r)
        rows = list(first.values())
    if limit and len(rows) > limit:   # stratified by language
        by = collections.defaultdict(list)
        for r in rows:
            by[r["lang"]].append(r)
        rng = random.Random(seed)
        per = max(1, limit // len(by))
        rows = [x for v in by.values() for x in rng.sample(v, min(per, len(v)))]
    mid = "facebook/mms-1b-all"
    proc = AutoProcessor.from_pretrained(mid)
    model = Wav2Vec2ForCTC.from_pretrained(mid).cuda().eval()
    cur = None
    out = []
    for r in sorted(rows, key=lambda r: r["lang"]):
        if r["lang"] != cur:
            cur = r["lang"]
            proc.tokenizer.set_target_lang(MMS_LANG[cur])
            model.load_adapter(MMS_LANG[cur])
        wav, sr = sf.read(f"{audio_dir}/{r['wav']}", dtype="float32")
        x = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
        inp = proc(x, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            ids = model(inp.input_values.cuda()).logits.argmax(-1)[0]
        hyp = _norm_hyp(proc.decode(ids))
        ref = _norm_ref(r["text"], r["lang"])
        rc, hc = ref.replace(" ", ""), hyp.replace(" ", "")
        e = Levenshtein.distance(rc, hc)
        out.append(dict(r, ref=ref, hyp=hyp, edits=e, ref_chars=len(rc), cer=round(e / max(1, len(rc)), 4)))
    with open(f"{audio_dir}/cer_mms.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    VOL.commit()
    by = collections.defaultdict(list)
    for r in out:
        by[r["lang"]].append(r)
    agg = lambda rs: round(100 * sum(r["edits"] for r in rs) / max(1, sum(r["ref_chars"] for r in rs)), 2)
    summ = {"dir": audio_dir, "n": len(out), "cer_pct": agg(out),
            "median_utt_cer_pct": round(100 * float(np.median([r["cer"] for r in out])), 2) if out else None,
            "fail_gt50_pct": round(100 * sum(r["cer"] > .5 for r in out) / max(1, len(out)), 2),
            "by_lang": {k: {"n": len(v), "cer_pct": agg(v)} for k, v in sorted(by.items())},
            "by_category": {c: {"n": sum(r.get("category") == c for r in out),
                                "cer_pct": agg([r for r in out if r.get("category") == c])}
                            for c in sorted({r.get("category") for r in out if r.get("category")})}}
    print(json.dumps(summ, indent=1), flush=True)
    return summ


@app.local_entrypoint()
def score(dirs: str, limit: int = 0):
    for d in dirs.split(","):
        s = cer.remote(d, limit)
        path = os.path.join(HERE, "logs", "cer_" + d.strip("/").replace("/", "_") + ".json")
        json.dump(s, open(path, "w"), indent=1, ensure_ascii=False)
        print(json.dumps(s, ensure_ascii=False))


qwen_image = (modal.Image.debian_slim(python_version="3.11").apt_install("libsndfile1", "ffmpeg")
              .pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
              .pip_install("qwen-asr", "rapidfuzz", "soundfile").env({"HF_HOME": HF}))
QWEN_LANG = {"en": "English", "hi": "Hindi"}   # the only two of the 12 that Qwen3-ASR lists; the rest run with language=None


@app.function(image=qwen_image, gpu="L4", volumes={"/vol": VOL}, timeout=3600, cpu=8, memory=32768)
def cer_qwen(audio_dir: str, batch: int = 16, langs: str = "en,hi"):
    """CER with Qwen/Qwen3-ASR-1.7B, the public one of Maya's three release judges, on the clips already scored by
    cer() (same clips, same references: cer_mms.jsonl), so the two judges are directly comparable."""
    import collections
    import unicodedata
    import torch
    from qwen_asr import Qwen3ASRModel
    from rapidfuzz.distance import Levenshtein
    VOL.reload()
    rows = [json.loads(l) for l in open(f"{audio_dir}/cer_mms.jsonl", encoding="utf-8")]
    if langs:   # Qwen3-ASR reads only en and hi among Maya's 12 languages
        keep = set(langs.split(","))
        rows = [r for r in rows if r["lang"] in keep]
    model = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0",
                                          max_inference_batch_size=batch, max_new_tokens=512)
    norm = lambda t: " ".join("".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t).lower().split())
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        res = model.transcribe(audio=[f"{audio_dir}/{r['wav']}" for r in chunk],
                               language=[QWEN_LANG.get(r["lang"]) for r in chunk])
        for r, x in zip(chunk, res):
            hyp = norm(x.text)
            rc, hc = r["ref"].replace(" ", ""), hyp.replace(" ", "")
            e = Levenshtein.distance(rc, hc)
            out.append({k: r[k] for k in ("cid", "wav", "id", "lang", "category", "ref", "ref_chars")} |
                       {"hyp_qwen": hyp, "lang_qwen": x.language, "edits": e, "cer": round(e / max(1, len(rc)), 4)})
        print(i + len(chunk), "/", len(rows), flush=True)
    with open(f"{audio_dir}/cer_qwen.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    VOL.commit()
    agg = lambda rs: round(100 * sum(r["edits"] for r in rs) / max(1, sum(r["ref_chars"] for r in rs)), 2)
    by = collections.defaultdict(list)
    for r in out:
        by[r["lang"]].append(r)
    summ = {"dir": audio_dir, "asr": "Qwen3-ASR-1.7B", "n": len(out), "cer_pct": agg(out),
            "fail_gt50_pct": round(100 * sum(r["cer"] > .5 for r in out) / max(1, len(out)), 2),
            "by_lang": {k: {"n": len(v), "cer_pct": agg(v)} for k, v in sorted(by.items())},
            "by_category": {c: {"n": sum(r.get("category") == c for r in out),
                                "cer_pct": agg([r for r in out if r.get("category") == c])}
                            for c in sorted({r.get("category") for r in out if r.get("category")})}}
    print(json.dumps(summ, indent=1), flush=True)
    return summ


@app.local_entrypoint()
def score_qwen(dirs: str):
    for d in dirs.split(","):
        s = cer_qwen.remote(d)
        path = os.path.join(HERE, "logs", "cerqwen_" + d.strip("/").replace("/", "_") + ".json")
        json.dump(s, open(path, "w"), indent=1, ensure_ascii=False)
        print(json.dumps(s, ensure_ascii=False))


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=3600, cpu=16, memory=65536)
def profile_engine(seats: int = 224, capacity: int = 2048, live_s: float = 90, fast: str = "", textset: str = "bench1200"):
    env = dict(os.environ, HF_HUB_OFFLINE="1", PROFILE_FAST=fast)
    subprocess.run([sys.executable, "/opt/maya_tools/profile_engine.py", "/tmp/prof.json", "--seats", str(seats),
                    "--capacity", str(capacity), "--live-s", str(live_s), "--texts", f"/opt/maya_data/{textset}.jsonl"],
                   env=env, cwd="/opt/maya3", check=True)
    return json.load(open("/tmp/prof.json"))


@app.local_entrypoint()
def prof(seats: int = 224, capacity: int = 2048, live_s: float = 90, label: str = "stock", fast: str = "",
         textset: str = "bench1200"):
    r = profile_engine.remote(seats, capacity, live_s, fast, textset)
    path = os.path.join(HERE, "logs", f"profile_{label}_{int(time.time())}.json")
    json.dump(r, open(path, "w"), indent=1)
    print(json.dumps({k: r.get(k) for k in ("gpu", "components", "live")}, indent=1))
    print("saved", path)


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=3600, cpu=8, memory=65536)
def test_depth_attn_fn():
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    subprocess.run([sys.executable, "/opt/maya_tools/test_depth_attn.py", "/tmp/t.json"], env=env, cwd="/opt/maya3",
                   check=True)
    return json.load(open("/tmp/t.json"))


@app.local_entrypoint()
def test_depth_attn():
    r = test_depth_attn_fn.remote()
    path = os.path.join(HERE, "logs", f"test_depth_attn_{int(time.time())}.json")
    json.dump(r, open(path, "w"), indent=1)
    print("unit max |diff|", r["unit_max_abs"])
    for b, row in r["depth_ab"].items():
        print(b, row)
    print("saved", path)


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=3600, cpu=8, memory=65536)
def test_mimi_prec_fn(audio_dir: str = "/vol/audio/ab1_stock/lanes224"):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    subprocess.run([sys.executable, "/opt/maya_tools/test_mimi_prec.py", "/tmp/m.json", audio_dir,
                    "/vol/audio/mimi_prec"], env=env, cwd="/opt/maya3", check=True)
    VOL.commit()
    return json.load(open("/tmp/m.json"))


@app.local_entrypoint()
def test_mimi_prec():
    r = test_mimi_prec_fn.remote()
    path = os.path.join(HERE, "logs", f"test_mimi_prec_{int(time.time())}.json")
    json.dump(r, open(path, "w"), indent=1)
    for k, v in r["configs"].items():
        print(k, v)
    print("saved", path)


@app.function(gpu=GPU, volumes={"/vol": VOL}, timeout=1800, cpu=4, memory=32768)
def run_tool_fn(script: str, args: str = ""):
    """Run tools/<script> on the GPU with /tmp/out.json as its first argument; returns that JSON."""
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    subprocess.run([sys.executable, f"/opt/maya_tools/{script}", "/tmp/out.json"] + [a for a in args.split() if a],
                   env=env, cwd="/opt/maya3", check=True)
    VOL.commit()
    return json.load(open("/tmp/out.json"))


@app.local_entrypoint()
def tool(script: str, args: str = ""):
    r = run_tool_fn.remote(script, args)
    path = os.path.join(HERE, "logs", f"{script.replace('.py', '')}_{int(time.time())}.json")
    json.dump(r, open(path, "w"), indent=1)
    print(json.dumps(r, indent=1)[:4000])
    print("saved", path)


@app.local_entrypoint()
def main(lanes: str = "224", seats: int = 224, capacity: int = 2048, duration: float = 240.0,
         ramp: float = 10.0, warm: float = 20.0, voice: str = "", extra: str = "", label: str = "upstream",
         busy_frac: float = -1.0, patch: str = "", textset: str = "bench1200", binary: bool = False, fast: str = "",
         langs: str = ""):
    r = bench.remote(lanes=lanes, seats=seats, capacity=capacity, duration=duration, ramp=ramp, warm=warm, voice=voice,
                     extra=extra, label=label, busy_frac=None if busy_frac < 0 else busy_frac, patch=patch,
                     textset=textset, binary=binary, fast=fast, langs=langs)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    path = os.path.join(HERE, "logs", f"bench_{label}_{int(time.time())}.json")
    json.dump(r, open(path, "w"), indent=1, ensure_ascii=False)
    for k, v in r["server_log_tail"].items():
        print(f"--- {k}", v[-800:])
    for row in r["runs"]:
        if row.get("failed"):
            print(row["tag"], "FAILED", row["failed"], row.get("trace", "")[-800:])
            continue
        print(row["tag"], row["lanes"], "audio-s/s", row["audio_s_per_s"], "stalls", row["stalls"], "TTFA steady", row["ttfa_steady"],
              "RTF steady", row["rtf_steady"], "underrun", row["underrun"],
              "tick p50/p99", row["tick_ms_p50"], row["tick_ms_p99"])
    print("saved", path)
