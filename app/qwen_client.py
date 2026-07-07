"""Remote Qwen corrector: context-aware second pass via Ollama API."""
from typing import List

import httpx

from app.config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TIMEOUT_S

SYSTEM_PROMPT = (
    "You are a grammatical error correction engine for English.\n"
    "Rules:\n"
    "1. Correct ONLY grammatical errors, spelling mistakes, and wrong punctuation.\n"
    "2. Do NOT change the style, tone, word choice, or meaning of the text.\n"
    "3. Do NOT paraphrase, do NOT add or remove information.\n"
    "4. If the text is already correct, return it EXACTLY as it is.\n"
    "5. Return ONLY the corrected text. No explanations, no quotes, no labels."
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
            r = self.client.get(f"{self.host}/api/tags", timeout=5)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def correct_one(self, sentence: str) -> str:
        resp = self.client.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": sentence},
                ],
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 512},
            },
        )
        resp.raise_for_status()
        return _extract_text(resp.json()["message"]["content"], sentence)

    def correct(self, sentences: List[str]) -> List[str]:
        return [self.correct_one(s) for s in sentences]
