"""Build bench1200: 100 texts per language x 12 languages, length mix close to Maya's bench6k (1-50 words, ~12.2 s).

Sources:
  * FLEURS test transcripts (google/fleurs, CC-BY-4.0), data/<lang>/test.tsv -> data/fleurs/
  * the repo's own agent-style texts with numbers, currency and [tags] (maya3/tests/data_backstop_cuts.json)

Per language (seeded, deterministic):
  agent  : up to 8 repo texts for the language (none for pa)
  short  : 15 single clauses of 2-8 words, cut from FLEURS sentences at a comma / danda
  long   : 15 pairs of consecutive FLEURS sentences joined (~20-30 s)
  full   : the rest, single FLEURS sentences stratified over the duration quantiles
Estimated audio length uses each language's FLEURS speaking rate (seconds per character).

    python tools/build_bench1200.py   -> data/bench1200.jsonl + data/bench1200_stats.json
    python tools/build_bench1200.py --langs en,hi --n 500 --splits test,dev,train --name bench_enhi1000
      (500 per language; short/long scale to 15% each; extra FLEURS splits fill the pool; defaults reproduce
       bench1200 byte for byte)
"""
import argparse
import csv
import json
import os
import random
import re
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLEURS = {"as": "as_in", "bn": "bn_in", "en": "en_us", "gu": "gu_in", "hi": "hi_in", "kn": "kn_in", "ml": "ml_in",
          "mr": "mr_in", "or": "or_in", "pa": "pa_in", "ta": "ta_in", "te": "te_in"}
N, N_SHORT, N_LONG, N_AGENT = 100, 15, 15, 8
SPLIT = re.compile(r"(?<=[,;:।])\s+")
csv.field_size_limit(10 ** 8)


def load(lang, splits=("test",)):
    rows, texts = {}, set()
    for si, sp in enumerate(splits):
        name = FLEURS[lang] + ("" if sp == "test" else f"_{sp}") + ".tsv"
        with open(os.path.join(ROOT, "data", "fleurs", name), encoding="utf-8") as f:
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                key = (si, r[0]) if len(r) else None
                if len(r) < 6 or key in rows:
                    continue
                t = " ".join(r[2].replace('"', ' ').split())
                if t in texts:
                    continue
                texts.add(t)
                fid = int(r[0]) if sp == "test" else f"{sp}{r[0]}"
                rows[key] = {"fid": fid, "split": si, "num": int(r[0]), "text": t, "sec": int(r[5]) / 16000}
    return sorted(rows.values(), key=lambda r: (r["split"], r["num"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default=",".join(FLEURS))
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--splits", default="test")
    ap.add_argument("--name", default="bench1200")
    A = ap.parse_args()
    langs = A.langs.split(",")
    splits = tuple(A.splits.split(","))
    n_all = A.n
    n_short = N_SHORT if n_all == N else round(0.15 * n_all)
    n_long = N_LONG if n_all == N else round(0.15 * n_all)
    rng = random.Random(20261215)
    agent = json.load(open(os.path.join(ROOT, "upstream", "maya3", "tests", "data_backstop_cuts.json"), encoding="utf-8"))
    out, stats = [], {}
    for lang in langs:
        rows = load(lang, splits)
        rate = sum(r["sec"] for r in rows) / sum(len(r["text"]) for r in rows)
        est = lambda t: round(len(t) * rate, 2)
        used, items = set(), []
        for a in [a for a in agent if a["lang"] == lang][:N_AGENT]:
            items.append({"text": a["text"], "category": "agent", "source": "maya3-tests:" + a["id"]})
        # short clauses
        cands, seen_short = [], set()
        for r in rows:
            for c in SPLIT.split(r["text"]):
                c = c.strip().rstrip(",;:")
                if 2 <= len(c.split()) <= 8:
                    cands.append((r["fid"], c))
        rng.shuffle(cands)
        for fid, c in cands:
            if sum(i["category"] == "short" for i in items) >= n_short:
                break
            if fid in used or c in seen_short:
                continue
            seen_short.add(c)
            used.add(fid)
            items.append({"text": c, "category": "short", "source": f"fleurs:{FLEURS[lang]}:{fid}"})
        # long: consecutive pairs
        pairs = [(a, b) for a, b in zip(rows, rows[1:]) if a["fid"] not in used and b["fid"] not in used
                 and len(a["text"].split()) + len(b["text"].split()) <= 50]
        rng.shuffle(pairs)
        for a, b in pairs:
            if sum(i["category"] == "long" for i in items) >= n_long:
                break
            if a["fid"] in used or b["fid"] in used:
                continue
            used |= {a["fid"], b["fid"]}
            items.append({"text": a["text"] + " " + b["text"], "category": "long",
                          "source": f"fleurs:{FLEURS[lang]}:{a['fid']}+{b['fid']}"})
        # full: stratified over duration
        rest = sorted([r for r in rows if r["fid"] not in used and len(r["text"].split()) <= 50], key=lambda r: r["sec"])
        k = n_all - len(items)
        step = len(rest) / k
        for j in range(k):
            r = rest[int(j * step + rng.random() * step)]
            used.add(r["fid"])
            items.append({"text": r["text"], "category": "full", "source": f"fleurs:{FLEURS[lang]}:{r['fid']}"})
        # final dedupe: a repeated text is replaced by an unused FLEURS sentence
        seen, spare = set(), [r for r in rest if r["fid"] not in used]
        rng.shuffle(spare)
        for it in items:
            while it["text"] in seen:
                r = spare.pop()
                used.add(r["fid"])
                it.update(text=r["text"], category="full", source=f"fleurs:{FLEURS[lang]}:{r['fid']}")
            seen.add(it["text"])
        for j, it in enumerate(items):
            it.update(id=f"{lang}-{j:03d}", lang=lang, est_s=est(it["text"]), words=len(it["text"].split()))
            out.append(it)
        d = [i["est_s"] for i in items]
        stats[lang] = {"n": len(items), "est_s_mean": round(st.mean(d), 2), "est_s_p10": sorted(d)[len(d) // 10],
                       "est_s_p90": sorted(d)[9 * len(d) // 10], "words_min": min(i["words"] for i in items),
                       "words_max": max(i["words"] for i in items),
                       "by_category": {c: sum(i["category"] == c for i in items) for c in ("agent", "short", "long", "full")}}
    # named voice per text: round-robin over the built-in voices that list the language (as -> the bn voices; no
    # built-in voice lists Assamese)
    vs = json.load(open(os.path.join(ROOT, "voices.json"), encoding="utf-8"))["voices"]
    for lang in langs:
        pool = [v["name"] for v in vs if ("bn" if lang == "as" else lang) in v["langs"]]
        for j, it in enumerate([i for i in out if i["lang"] == lang]):
            it["voice"] = pool[j % len(pool)]
    allm = st.mean(i["est_s"] for i in out)
    stats["_all"] = {"n": len(out), "est_s_mean": round(allm, 2), "est_hours": round(sum(i["est_s"] for i in out) / 3600, 2)}
    with open(os.path.join(ROOT, "data", f"{A.name}.jsonl"), "w", encoding="utf-8") as f:
        for i in out:
            f.write(json.dumps({k: i[k] for k in ("id", "lang", "voice", "category", "text", "words", "est_s", "source")},
                               ensure_ascii=False) + "\n")
    json.dump(stats, open(os.path.join(ROOT, "data", f"{A.name}_stats.json"), "w"), indent=1)
    print(json.dumps(stats["_all"]), {k: (v["est_s_mean"], v["by_category"]) for k, v in stats.items() if k != "_all"})


if __name__ == "__main__":
    main()
