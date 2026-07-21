# Hybrid GEC Service (GECToR + Qwen)

Two independent capabilities behind one FastAPI app:

1. **Error correction** (`POST /diagnose`) — hybrid GECToR + Qwen pipeline that
   finds, merges and types grammatical errors.
2. **Constructions markup** (`POST /constructions`) — spaCy + Qwen analysis that
   labels the grammatical constructions *actually used* in the text (tenses,
   voice, conditionals, modals, reported speech, relative clauses), with
   character offsets for frontend highlighting. No correction involved.

## Error correction pipeline

- **GECToR** (`gotutiyan/gector-roberta-base-5k`, runs locally) — fast first pass
  (~0.1–0.5s), strong on structural errors: agreement, prepositions, articles.
- **Qwen2.5:14B** (remote Ollama) — context-aware second pass (~2–4s), catches
  contextual tense errors, gerund/infinitive, etc.

Both models independently correct the **original** text. **ERRANT** aligns each
output against the original, extracts edits, and merges them: identical edits get
`found_by: ["gector", "qwen"]`, unique ones are attributed to their model, and
edits touching the same span with different replacements are flagged
`conflict: true`. Each error is typed (ERRANT code → category + description).

## Constructions pipeline

- **spaCy** (`en_core_web_sm`) — deterministic structural detection: tenses,
  passive voice, modals, relative-clause spans.
- **Qwen** — semantic layer for what syntax alone can't decide: conditional type,
  reported speech, defining vs non-defining relative clauses.

The layers own disjoint construction sets, so the merge is a union with one
join: Qwen's defining/non-defining label attaches to spaCy's relative-clause
span (comma heuristic as fallback). Explanations and examples always come from
`app/constructions_taxonomy.py` (28 constructions, 6 categories) — model output
never reaches the user directly.

## Setup

```bash
make install
```

or manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
```

`data/verb-form-vocab.txt` (required by GECToR) is included; originally from
<https://raw.githubusercontent.com/grammarly/gector/master/data/verb-form-vocab.txt>

## Configuration

No host addresses are committed. Copy the template and fill it in:

```bash
cp .env.example .env   # make install does this too, if .env is missing
```

`app/config.py` loads `.env` from the project root at import time; real
environment variables take precedence over the file, and `.env` is gitignored.
The Makefile also reads it, so `make run` / `make health` follow `API_HOST` and
`API_PORT`. Without a `.env`, Ollama defaults to `http://localhost:11434`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST_URL` | `http://localhost:11434` | Remote Ollama base URL |
| `OLLAMA_MODEL` | `qwen2.5:14b` | Model tag to generate with |
| `OLLAMA_TIMEOUT_S` | `60` | Generation request timeout |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | Where uvicorn binds |
| `MAX_TEXT_LENGTH` | `20000` | Request body limit (chars) |

Model-tuning knobs (`GECTOR_*`, `QWEN_*`) are listed commented-out in
`.env.example`; see `app/config.py` for their defaults.

The remote machine must run Ollama with `OLLAMA_HOST=0.0.0.0:11434` and have
`qwen2.5:14b` pulled.

## Run the server

```bash
make run   # uvicorn app.main:app, bound to $API_HOST:$API_PORT
```

GECToR + ERRANT load at startup (~30s); spaCy loads lazily on the first
`/constructions` request. Interactive docs at <http://127.0.0.1:8000/docs>.

### Endpoints

- `GET /health` — readiness + remote Ollama reachability
- `POST /diagnose` — body `{"text": "..."}`, returns original text, both
  corrections, merged typed error list with `found_by` attribution, stats, timing
- `POST /constructions` — body `{"text": "..."}`, returns the constructions found
  with `type`, `category`, `text`, `start`/`end`, `source`, `explanation`,
  `example`

```bash
curl -X POST http://127.0.0.1:8000/diagnose \
  -H "Content-Type: application/json" \
  -d '{"text": "After I finish my homework, I go home yesterday."}'

curl -X POST http://127.0.0.1:8000/constructions \
  -H "Content-Type: application/json" \
  -d '{"text": "She has been working here for five years."}'
```

## Test

```bash
make test                  # error pipeline, end-to-end
make test-constructions    # constructions acceptance suite
```

`test_hybrid.py` runs an error-dense text through the full pipeline and prints
error tables (per model, per category) plus timing; full JSON goes to
`last_test_result.json`.

`test_constructions.py` checks expected/forbidden constructions, span coverage
and offset integrity (`text[start:end] == construction.text`). Cases that need
the Qwen layer are skipped with a warning when Ollama is unreachable, so the
spaCy-owned cases still run offline.

## Layout

- `app/config.py` — hosts, model ids, thresholds (env-overridable)
- `app/main.py` — FastAPI app, `/health` + `/diagnose`
- `app/gector_model.py` — local GECToR wrapper
- `app/qwen_client.py` — Ollama HTTP client with strict correction prompt
- `app/merge.py` — ERRANT alignment + deduplication of edits
- `app/error_types.py` — ERRANT code → category / human-readable mapper
- `app/pipeline.py` — orchestrates the hybrid pass, stats, timing
- `app/constructions_api.py` — `/constructions` route
- `app/constructions_analyzer.py` — merges the two detection layers
- `app/spacy_constructions.py` — structural (spaCy) detection
- `app/qwen_constructions.py` — semantic (Qwen) classification
- `app/constructions_taxonomy.py` — canonical ids, categories, explanations

## Known behaviors

- GECToR pins `transformers<5` (5.x breaks its model loading).
- If both models fix the same span differently (e.g. `don't` → `does` vs
  `doesn't`), both variants appear as separate errors marked `conflict: true`.
- Qwen output is post-processed to strip occasional wrappers ("Corrected:", quotes).
- Qwen spans that can't be located verbatim in the sentence are dropped rather
  than guessed at, so a construction can silently go undetected.
- Both endpoints return `503` when Ollama is unreachable and `502` on other
  pipeline errors.
