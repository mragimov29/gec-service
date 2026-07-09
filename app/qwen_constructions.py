"""Qwen semantic classifier for grammatical constructions via Ollama.

Independent from the correction client (app.qwen_client): different endpoint
(/api/generate), different contract (constrained JSON, not free text).

Qwen owns what needs meaning, not structure: conditionals, modal functions,
reported speech, and the defining/non-defining label for relative clauses.
Its ONLY output is JSON: {"constructions": [{"type", "span"}, ...]} — an
object at the root because Ollama's format="json" grammar cannot produce a
top-level array. All learner-facing text comes from the taxonomy, never from
the model.
"""
import json
import logging
import re

import httpx

from app.config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT_S, QWEN_PING_TIMEOUT_S

logger = logging.getLogger(__name__)

QWEN_CONSTRUCTIONS_NUM_PREDICT = 512

# The only ids Qwen is allowed to emit; anything else is dropped on parse.
QWEN_TYPES = frozenset({
    "zero_conditional",
    "first_conditional",
    "second_conditional",
    "third_conditional",
    "mixed_conditional",
    "modal_ability",
    "modal_permission",
    "modal_possibility",
    "modal_obligation",
    "modal_prohibition",
    "modal_deduction",
    "modal_advice",
    "reported_speech",
    "defining_relative_clause",
    "non_defining_relative_clause",
})


class QwenConstructionsUnavailableError(Exception):
    """Raised when the remote Ollama server cannot be reached."""


SYSTEM_PROMPT = (
    "You are a grammar construction classifier for English learner texts.\n"
    "You detect ONLY these constructions, using EXACTLY these type ids:\n"
    "- Conditionals: zero_conditional, first_conditional, second_conditional, "
    "third_conditional, mixed_conditional\n"
    "- Modal functions: modal_ability, modal_permission, modal_possibility, "
    "modal_obligation, modal_prohibition, modal_deduction, modal_advice\n"
    "- reported_speech\n"
    "- Relative clauses: defining_relative_clause (essential, NO commas "
    "around the clause), non_defining_relative_clause (extra info, set off "
    "by commas)\n\n"
    "OUTPUT RULES:\n"
    "1. Output ONLY a JSON object with one key: "
    '{"constructions": [...]}. No prose, no explanations, no markdown.\n'
    '2. Each array item is {"type": "<id from the list>", "span": "<substring>"}.\n'
    "3. \"span\" is an exact substring of the sentence, copied character for "
    "character.\n"
    "4. Analyze EVERY clause of the sentence, including clauses after 'and', "
    "'or', 'but' and inside subordinate clauses. Add one item per "
    "construction found — never stop after the first.\n"
    '5. If no listed construction is present, output {"constructions": []}.\n\n'
    "SPAN RULES:\n"
    "- Modals: span = the modal + its main verb only (e.g. \"must submit\"), "
    "nothing more.\n"
    "- Reported speech: span = the reporting verb + the reported clause only.\n"
    "- Conditionals: span = BOTH clauses, from the start of the if-clause (or "
    "inverted clause) to the end of the result clause. Never truncate.\n\n"
    "CONDITIONALS — decide the type from BOTH clauses:\n"
    "- zero_conditional: if + present simple, present simple (general truth).\n"
    "- first_conditional: if + present simple, will/can/may + base verb.\n"
    "- second_conditional: if + past simple, would/could/might + base verb.\n"
    "- third_conditional: if + past perfect, would/could/might HAVE + past "
    "participle. Both clauses are about the past.\n"
    "- mixed_conditional: the clauses have DIFFERENT times. Most common: if + "
    "past perfect, would + base verb (a present result, often with 'now' or "
    "'today'). Also: if + past simple, would have + past participle.\n"
    "- Inverted conditionals have no 'if' and follow the same typing rules: "
    "'Had I known...' = if I had known; 'Were I you...' = if I were you; "
    "'Should you need...' = if you need.\n\n"
    "MODALS — classify by MEANING in context, not by the word alone:\n"
    "- can/could: ability, permission, or possibility (choose by context)\n"
    "- may/might: possibility or permission\n"
    "- must: obligation (rule/necessity) or deduction (logical conclusion "
    "from evidence)\n"
    "- mustn't, can't (= not allowed): prohibition\n"
    "- should/ought to: advice\n"
    "- have to/has to/had to: obligation\n"
    "- will/would: emit only when clearly modal (willingness, polite "
    "request), NOT for plain future tense.\n\n"
    "REPORTED SPEECH — emit ONLY if the sentence contains a reporting verb "
    "(say, tell, ask, report, claim, state, mention, explain, announce, "
    "warn, add, reply, insist, suggest, admit, deny) introducing what "
    "someone said, with 'that', a wh-word, or backshifted indirect speech. "
    "Passive voice, relative clauses and other subordinate clauses are NOT "
    "reported speech on their own.\n\n"
    "EXAMPLES:\n"
    "Sentence: If I were rich, I would travel the world.\n"
    'Output: {"constructions": [{"type": "second_conditional", "span": "If I were rich, I would travel the world"}]}\n\n'
    "Sentence: If I had taken that job, I would be rich now.\n"
    'Output: {"constructions": [{"type": "mixed_conditional", "span": "If I had taken that job, I would be rich now"}]}\n\n'
    "Sentence: Had she studied, she would have passed the exam.\n"
    'Output: {"constructions": [{"type": "third_conditional", "span": "Had she studied, she would have passed the exam"}]}\n\n'
    "Sentence: You must submit the form by Friday.\n"
    'Output: {"constructions": [{"type": "modal_obligation", "span": "must submit"}]}\n\n'
    "Sentence: That must be the postman at the door.\n"
    'Output: {"constructions": [{"type": "modal_deduction", "span": "must be"}]}\n\n'
    "Sentence: You may leave now, but you must be back by five.\n"
    'Output: {"constructions": [{"type": "modal_permission", "span": "may leave"}, '
    '{"type": "modal_obligation", "span": "must be back"}]}\n\n'
    "Sentence: Pay the fine, or you might lose your licence.\n"
    'Output: {"constructions": [{"type": "modal_possibility", "span": "might lose"}]}\n\n'
    "Sentence: He said he was feeling tired.\n"
    'Output: {"constructions": [{"type": "reported_speech", "span": "said he was feeling tired"}]}\n\n'
    "Sentence: The report was written by the intern.\n"
    'Output: {"constructions": []}\n\n'
    "Sentence: The car that was stolen belongs to me.\n"
    'Output: {"constructions": [{"type": "defining_relative_clause", "span": "that was stolen"}]}\n\n'
    "Sentence: People who live in this street are friendly.\n"
    'Output: {"constructions": [{"type": "defining_relative_clause", "span": "who live in this street"}]}\n\n'
    "Sentence: My car, which is red, is very fast.\n"
    'Output: {"constructions": [{"type": "non_defining_relative_clause", "span": "which is red"}]}\n\n'
    "Sentence: I walked to the shop and bought milk.\n"
    'Output: {"constructions": []}\n\n'
    "NOW CLASSIFY THE SENTENCE. OUTPUT ONLY THE JSON OBJECT."
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _parse_items(raw: str) -> list[dict]:
    """Defensively parse the model output into validated {type, span} items."""
    text = raw.strip()
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)
    # Drop any leading prose before the first JSON value.
    first = min((i for i in (text.find("["), text.find("{")) if i != -1), default=-1)
    if first > 0:
        text = text[first:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        logger.debug("Qwen constructions: unparseable output %r", raw)
        return []

    if isinstance(data, dict):
        # Expected shape: {"constructions": [...]}. Also tolerates any other
        # single-list wrapper key, or a single bare item.
        wrapped = next((v for v in data.values() if isinstance(v, list)), None)
        data = wrapped if wrapped is not None else [data]
    if not isinstance(data, list):
        return []

    items = []
    for entry in data:
        if not isinstance(entry, dict):
            continue
        ctype, span = entry.get("type"), entry.get("span")
        if ctype not in QWEN_TYPES:
            logger.debug("Qwen constructions: dropping unknown type %r", ctype)
            continue
        if not isinstance(span, str) or not span.strip():
            logger.debug("Qwen constructions: dropping item without span: %r", entry)
            continue
        items.append({"type": ctype, "span": span})
    return items


class QwenConstructionClassifier:
    def __init__(self, host: str = OLLAMA_HOST, model: str = OLLAMA_MODEL):
        self.host = host.rstrip("/")
        self.model = model
        self.client = httpx.Client(timeout=OLLAMA_TIMEOUT_S)

    def ping(self) -> bool:
        try:
            r = self.client.get(f"{self.host}/api/tags", timeout=QWEN_PING_TIMEOUT_S)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def classify_sentence(self, sentence: str) -> list[dict]:
        """Return validated [{"type", "span"}] items for one sentence."""
        try:
            resp = self.client.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "system": SYSTEM_PROMPT,
                    "prompt": f"Sentence: {sentence}\nOutput:",
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.0,
                        "top_k": 1,
                        "num_predict": QWEN_CONSTRUCTIONS_NUM_PREDICT,
                    },
                },
            )
        except httpx.TransportError as exc:
            raise QwenConstructionsUnavailableError(
                f"Qwen (Ollama) is unreachable at {self.host}: {exc}"
            ) from exc
        resp.raise_for_status()
        return _parse_items(resp.json()["response"])
