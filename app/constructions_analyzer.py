"""Constructions analyzer: spaCy (structural) + Qwen (semantic), merged.

The two layers own disjoint construction sets, so the merge is a plain union
with a single join: Qwen's defining/non-defining label attaches to spaCy's
relative-clause span (comma heuristic as fallback). Every construction is then
enriched with learner-facing text from the taxonomy.
"""
import logging

import spacy
from pydantic import BaseModel

from app.constructions_taxonomy import CONSTRUCTIONS
from app.qwen_constructions import QwenConstructionClassifier
from app.spacy_constructions import Detection, RelativeClauseCandidate, detect

logger = logging.getLogger(__name__)

RELATIVE_CLAUSE_TYPES = ("defining_relative_clause", "non_defining_relative_clause")


class Construction(BaseModel):
    type: str           # canonical id, e.g. "present_perfect"
    category: str       # tense | voice | conditional | modal | reported_speech | relative_clause
    text: str           # exact span substring of the input
    start: int          # char offset (inclusive)
    end: int            # char offset (exclusive)
    source: str         # "spacy" | "qwen" | "hybrid"
    explanation: str    # from the taxonomy (never from model output)
    example: str | None  # canonical reference example from the taxonomy


class ConstructionsResponse(BaseModel):
    text: str
    constructions: list[Construction]


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


class ConstructionsAnalyzer:
    def __init__(self):
        self.nlp = spacy.load("en_core_web_sm")
        self.qwen = QwenConstructionClassifier()

    def analyze(self, text: str) -> ConstructionsResponse:
        doc = self.nlp(text)
        spacy_detections, relcl_candidates = detect(doc)

        qwen_detections: list[Detection] = []
        for sent in doc.sents:
            for item in self.qwen.classify_sentence(sent.text):
                local = sent.text.find(item["span"])
                if local == -1:
                    logger.debug(
                        "Qwen span %r not found in sentence %r; skipping",
                        item["span"], sent.text,
                    )
                    continue
                start = sent.start_char + local
                qwen_detections.append(
                    Detection(item["type"], start, start + len(item["span"]))
                )

        relcl_labels = [d for d in qwen_detections if d.type in RELATIVE_CLAUSE_TYPES]
        qwen_owned = [d for d in qwen_detections if d.type not in RELATIVE_CLAUSE_TYPES]

        constructions = (
            [self._build(text, d, "spacy") for d in spacy_detections]
            + [self._build(text, d, "qwen") for d in qwen_owned]
            + [self._join_relative_clause(text, cand, relcl_labels)
               for cand in relcl_candidates]
        )

        seen: set[tuple[str, int, int]] = set()
        unique = []
        for c in sorted(constructions, key=lambda c: (c.start, c.end)):
            key = (c.type, c.start, c.end)
            if key not in seen:
                seen.add(key)
                unique.append(c)

        return ConstructionsResponse(text=text, constructions=unique)

    def _join_relative_clause(
        self,
        text: str,
        candidate: RelativeClauseCandidate,
        qwen_labels: list[Detection],
    ) -> Construction:
        """Attach Qwen's definiteness to the spaCy relcl span (span overlap)."""
        for label in qwen_labels:
            if _overlaps(candidate.start, candidate.end, label.start, label.end):
                detection = Detection(label.type, candidate.start, candidate.end)
                return self._build(text, detection, "hybrid")
        # Qwen said nothing about this span: fall back to the comma heuristic.
        detection = Detection(candidate.provisional_type, candidate.start, candidate.end)
        return self._build(text, detection, "spacy")

    @staticmethod
    def _build(text: str, detection: Detection, source: str) -> Construction:
        info = CONSTRUCTIONS[detection.type]
        return Construction(
            type=detection.type,
            category=info["category"],
            text=text[detection.start:detection.end],
            start=detection.start,
            end=detection.end,
            source=source,
            explanation=info["explanation"],
            example=info.get("example"),
        )
