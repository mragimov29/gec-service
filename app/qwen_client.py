"""Remote Qwen corrector: context-aware second pass via Ollama API."""
from typing import List

import httpx

from app.config import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_S,
    QWEN_NUM_PREDICT,
    QWEN_PING_TIMEOUT_S,
    QWEN_TEMPERATURE,
)

class QwenUnavailableError(Exception):
    """Raised when the remote Ollama server cannot be reached."""


SYSTEM_PROMPT = (
    "You are a surgical grammar correction engine for English text.\n\n"
    "CRITICAL RULES:\n"
    "1. Correct ONLY grammatical errors: tenses, agreement, articles, prepositions, punctuation, spelling.\n"
    "2. Do NOT change style, tone, voice, word choice, sentence structure, or meaning.\n"
    "3. Do NOT paraphrase, do NOT reword, do NOT restructure.\n"
    "4. Do NOT add or remove words unless required for grammar.\n"
    "5. Do NOT add any explanations, notes, comments, or meta-text.\n"
    "6. Do NOT output anything except the corrected text.\n"
    "7. If the text is already correct, output it EXACTLY as input.\n"
    "8. NEVER wrap output in quotes, labels, or formatting.\n\n"
    "EXAMPLES:\n"
    "Input: I goes to school yesterday.\n"
    "Output: I went to school yesterday.\n\n"
    "Input: She dont like apples.\n"
    "Output: She doesn't like apples.\n\n"
    "Input: The team are working hard.\n"
    "Output: The team is working hard.\n\n"
    "Input: After I finish homework, I go to bed.\n"
    "Output: After I finish homework, I go to bed.\n\n"
    "Input: We are enjoy swimming.\n"
    "Output: We enjoyed swimming.\n\n"
    "NOW CORRECT THE USER TEXT. OUTPUT ONLY THE CORRECTED TEXT."
)


def _extract_text(raw: str, original: str) -> str:
    """Strip wrapping the LLM sometimes adds despite instructions."""
    text = raw.strip()
    for prefix in ("Corrected text:", "Corrected:", "Output:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and '"' not in original:
        text = text[1:-1]
    return text


class QwenCorrector:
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

    def correct_one(self, sentence: str) -> str:
        try:
            resp = self.client.post(
                f"{self.host}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": sentence},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": QWEN_TEMPERATURE,
                        "num_predict": QWEN_NUM_PREDICT,
                    },
                },
            )
        except httpx.TransportError as exc:
            raise QwenUnavailableError(
                f"Qwen (Ollama) is unreachable at {self.host}: {exc}"
            ) from exc
        resp.raise_for_status()
        return _extract_text(resp.json()["message"]["content"], sentence)

    def correct(self, sentences: List[str]) -> List[str]:
        return [self.correct_one(s) for s in sentences]
