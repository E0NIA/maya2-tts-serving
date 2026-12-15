# Text sets

Maya's release benchmark, **bench6k**, is not publicly available. It is described on the model card as 6,000 held-out
texts, 500 per language, 31 content categories, 1-50 words. These sets stand in for it. Both are built by
`tools/build_bench1200.py`, which is seeded and deterministic.

| | bench6k (Maya release) | `bench1200.jsonl` | `bench_enhi1000.jsonl` |
|---|---|---|---|
| languages | 12 | 12 (`as bn en gu hi kn ml mr or pa ta te`) | English, Hindi |
| texts | 6,000 (500 per language) | 1,200 (100 per language) | 1,000 (500 per language) |
| words | 1-50 | 2-50 (median 19) | 2-50 (median 22) |
| mean audio per text | 12.2 s | about 12.7 s (estimated) | about 10.8 s (estimated) |
| voices | built-in named voices | built-in named voices, round-robin per language | same |
| FLEURS splits used | - | test | test + dev + train |

No built-in voice lists Assamese, so `as` texts use the Bengali-capable voices.

Each row has `id, lang, voice, category, text, words, est_s, source`. There are four categories:

- `full`: single FLEURS sentences, stratified over duration;
- `short`: 2-8 word clauses cut from FLEURS sentences;
- `long`: two consecutive FLEURS sentences joined, at most 50 words;
- `agent`: the inference repo's own agent-style test texts, with numbers, currency and `[tags]`.

bench1200 has 806 `full`, 180 `short`, 180 `long` and 34 `agent` texts. bench_enhi1000 has 347 `full`, 75 `short`, 75 `long` and 3 `agent` texts per language.

## Rebuilding

```bash
mkdir -p data/fleurs
for l in as_in bn_in en_us gu_in hi_in kn_in ml_in mr_in or_in pa_in ta_in te_in; do
  curl -sL -o data/fleurs/$l.tsv https://huggingface.co/datasets/google/fleurs/resolve/main/data/$l/test.tsv; done
for l in en_us hi_in; do for s in dev train; do
  curl -sL -o data/fleurs/${l}_$s.tsv https://huggingface.co/datasets/google/fleurs/resolve/main/data/$l/$s.tsv; done; done
curl -sL -o voices.json https://huggingface.co/maya-research/maya2-native/resolve/main/voices/voices.json
python tools/build_bench1200.py
python tools/build_bench1200.py --langs en,hi --n 500 --splits test,dev,train --name bench_enhi1000
```

The builder also reads `upstream/maya3/tests/data_backstop_cuts.json`, which comes from the pinned inference repo clone.

## Sources and licences

- FLEURS (google/fleurs) transcriptions, CC-BY-4.0. Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", 2022.
- Maya2-native inference repository test data and voice names, Apache-2.0.
