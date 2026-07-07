"""Merge GECToR and Qwen corrections into a unified error list via ERRANT.

For each sentence, ERRANT aligns the original against each model's output
and extracts edits. Edits that share the same original span AND the same
correction are merged into one error with found_by = [gector, qwen].
"""
from typing import Dict, List

import errant

from app.error_types import describe


class HybridMerger:
    def __init__(self):
        self.annotator = errant.load("en")

    def split_sentences(self, text: str) -> List[str]:
        doc = self.annotator.nlp(text.strip())
        return [s.text.strip() for s in doc.sents if s.text.strip()]

    def _edits(self, orig_parsed, corrected: str):
        cor_parsed = self.annotator.parse(corrected)
        return self.annotator.annotate(orig_parsed, cor_parsed)

    def merge_sentence(self, original: str, gector_out: str, qwen_out: str,
                       sentence_index: int) -> List[Dict]:
        orig_parsed = self.annotator.parse(original)
        found: Dict[tuple, Dict] = {}

        for source, corrected in (("gector", gector_out), ("qwen", qwen_out)):
            if corrected.strip() == original.strip():
                continue
            for edit in self._edits(orig_parsed, corrected):
                key = (edit.o_start, edit.o_end, edit.o_str, edit.c_str)
                if key in found:
                    if source not in found[key]["found_by"]:
                        found[key]["found_by"].append(source)
                else:
                    info = describe(edit.type)
                    found[key] = {
                        "original": edit.o_str,
                        "correction": edit.c_str,
                        "type": info["type"],
                        "category": info["category"],
                        "human_readable": info["human_readable"],
                        "found_by": [source],
                        "sentence_index": sentence_index,
                        "start_token": edit.o_start,
                        "end_token": edit.o_end,
                    }

        return sorted(found.values(), key=lambda e: (e["start_token"], e["end_token"]))
