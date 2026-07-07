# Hybrid GEC Service (GECToR + Qwen)

Grammatical error correction service combining two complementary models:

- **GECToR** (`gotutiyan/gector-roberta-base-5k`, runs locally) — fast first pass
  (~0.1–0.5s), strong on structural errors: agreement, prepositions, articles.
- **Qwen2.5:14B** (remote Ollama at `192.168.68.91:11434`) — context-aware second
  pass (~2–4s), catches contextual tense errors, gerund/infinitive, etc.

Both models independently correct the **original** text. **ERRANT** aligns each
output against the original, extracts edits, and merges them: identical edits get
`found_by: ["gector", "qwen"]`, unique ones are attributed to their model. Each
error is typed (ERRANT code → category + human-readable description).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
```

`data/verb-form-vocab.txt` (required by GECToR) is included; originally from
https://raw.githubusercontent.com/grammarly/gector/master/data/verb-form-vocab.txt

The remote machine must run Ollama with `OLLAMA_HOST=0.0.0.0:11434` and have
`qwen2.5:14b` pulled. Override defaults via env vars (see `app/config.py`):
`OLLAMA_HOST_URL`, `OLLAMA_MODEL`, `GECTOR_MODEL_ID`, `API_PORT`.

## Run the server

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Models load once at startup (~30s). Endpoints:

- `GET /health` — readiness + remote Ollama reachability
- `POST /diagnose-hybrid` — body `{"text": "..."}`, returns original text, both
  corrections, merged typed error list with `found_by` attribution, stats, timing

```bash
curl -X POST http://127.0.0.1:8000/diagnose-hybrid \
  -H "Content-Type: application/json" \
  -d '{"text": "After I finish my homework, I go home yesterday."}'
```

## Test

```bash
.venv/bin/python test_hybrid.py
```

Runs an error-dense text through the full pipeline and prints error tables
(per model, per category) plus timing; full JSON goes to `last_test_result.json`.

## Layout

- `app/config.py` — hosts, model ids, thresholds (env-overridable)
- `app/gector_model.py` — local GECToR wrapper
- `app/qwen_client.py` — Ollama HTTP client with strict correction prompt
- `app/merge.py` — ERRANT alignment + deduplication of edits
- `app/error_types.py` — ERRANT code → category / human-readable mapper
- `app/pipeline.py` — orchestrates the hybrid pass, stats, timing
- `app/main.py` — FastAPI app

## Known behaviors

- GECToR pins `transformers<5` (5.x breaks its model loading).
- If both models fix the same span differently (e.g. `don't` → `does` vs
  `doesn't`), both variants appear as separate errors with their own `found_by`.
- Qwen output is post-processed to strip occasional wrappers ("Corrected:", quotes).
