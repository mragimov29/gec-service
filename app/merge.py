"""Merge GECToR and Qwen corrections into a unified error list via ERRANT.

For each sentence, ERRANT aligns the original against each model's output
and extracts edits. Edits that share the same original span AND the same
correction are merged into one error with found_by = [gector, qwen].

When both models edit the same span but propose different corrections,
Qwen wins: the GECToR variant is dropped and the surviving error is
marked conflict=True (found_by=[qwen]). Qwen understands sentence
context better and was consistently right on conflicts in our tests,
while GECToR occasionally inverts the meaning (e.g. "dont" -> "did").
"""
import logging
from typing import Dict, List

import errant

from app.error_types import describe

logger = logging.getLogger(__name__)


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
                        "conflict": False,
                        "sentence_index": sentence_index,
                        "start_token": edit.o_start,
                        "end_token": edit.o_end,
                    }

        errors = self._resolve_conflicts(found)
        return sorted(errors, key=lambda e: (e["start_token"], e["end_token"]))

    @staticmethod
    def _resolve_conflicts(found: Dict[tuple, Dict]) -> List[Dict]:
        """Drop GECToR-only corrections on spans where Qwen proposed a different one."""
        by_span: Dict[tuple, List[Dict]] = {}
        for (o_start, o_end, o_str, _c_str), error in found.items():
            by_span.setdefault((o_start, o_end, o_str), []).append(error)

        resolved: List[Dict] = []
        for (o_start, o_end, o_str), errors in by_span.items():
            if len(errors) == 1:
                resolved.extend(errors)
                continue
            # Same span, different corrections. Keep Qwen-backed variants only.
            qwen_errors = [e for e in errors if "qwen" in e["found_by"]]
            gector_only = [e for e in errors if "qwen" not in e["found_by"]]
            if qwen_errors and gector_only:
                for winner in qwen_errors:
                    winner["conflict"] = True
                for loser in gector_only:
                    logger.info(
                        "[Conflict] tokens %d-%d, %r: GECToR proposed %r, "
                        "Qwen proposed %r -> keeping Qwen",
                        o_start, o_end, o_str,
                        loser["correction"], qwen_errors[0]["correction"],
                    )
                resolved.extend(qwen_errors)
            else:
                # Multiple variants from the same source; nothing to arbitrate.
                resolved.extend(errors)
        return resolved
