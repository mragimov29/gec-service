"""Hybrid GEC pipeline: GECToR (local) + Qwen (remote Ollama) merged via ERRANT."""
import time
from typing import Dict

from app.gector_model import GectorCorrector
from app.merge import HybridMerger
from app.qwen_client import QwenCorrector


class HybridPipeline:
    def __init__(self):
        self.merger = HybridMerger()      # loads spaCy/ERRANT
        self.gector = GectorCorrector()   # loads GECToR weights
        self.qwen = QwenCorrector()       # HTTP client to remote Ollama

    def diagnose(self, text: str) -> Dict:
        t_start = time.perf_counter()
        sentences = self.merger.split_sentences(text)

        t0 = time.perf_counter()
        gector_outs = self.gector.correct(sentences)
        gector_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        qwen_outs = self.qwen.correct(sentences)
        qwen_time = time.perf_counter() - t0

        errors = []
        for i, (orig, g_out, q_out) in enumerate(zip(sentences, gector_outs, qwen_outs)):
            errors.extend(self.merger.merge_sentence(orig, g_out, q_out, i))

        return {
            "original_text": text,
            "sentences": sentences,
            "corrections": {
                "gector": " ".join(gector_outs),
                "qwen": " ".join(qwen_outs),
            },
            "errors": errors,
            "stats": {
                "total_errors": len(errors),
                "found_by_gector": sum(1 for e in errors if "gector" in e["found_by"]),
                "found_by_qwen": sum(1 for e in errors if "qwen" in e["found_by"]),
                "found_by_both": sum(1 for e in errors if len(e["found_by"]) == 2),
                "conflicts": sum(1 for e in errors if e["conflict"]),
            },
            "timing": {
                "gector_s": round(gector_time, 3),
                "qwen_s": round(qwen_time, 3),
                "total_s": round(time.perf_counter() - t_start, 3),
            },
        }
