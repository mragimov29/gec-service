"""spaCy structural detection of grammatical constructions.

Owns what is recoverable from morphology and the dependency tree:
the 12 tense/aspect combinations, passive voice, and relative-clause spans
(with a provisional comma-based definiteness that Qwen may override).

Semantic constructions (conditionals, modal functions, reported speech)
are deliberately NOT detected here — that is the Qwen layer's job.
"""
import logging
from dataclasses import dataclass

from spacy.tokens import Doc, Token

logger = logging.getLogger(__name__)

FUTURE_MODAL_LEMMAS = {"will", "shall"}

# Tags of finite verb forms; anything else needs morph VerbForm=Fin to count.
FINITE_TAGS = {"VBZ", "VBP", "VBD", "MD"}

# Dependency roles under which a participle is functioning as an adjective
# ("are frustrated" acomp, "a broken phone" amod), never as a tensed verb.
ADJECTIVAL_DEPS = {"amod", "acomp"}

# Semi-modal "be/verb + to-infinitive" idioms that must not be analyzed as
# passive or continuous: lemma -> tags in which the idiom reading applies
# ("was supposed to start", "is going to rain", "used to call").
SEMI_MODAL_PARTICIPLES: dict[str, tuple[str, ...]] = {
    "suppose": ("VBN",),
    "go": ("VBG",),
    "use": ("VBN", "VBD"),
}

RELATIVIZERS = {"who", "whom", "whose", "which", "that"}
# 'when'/'where' introduce a relative clause only with a noun antecedent
# ("the day when...", "the house where..."); clause-initial when/where on a
# verb is a temporal/locative adverbial clause.
NOUN_ANCHORED_RELATIVIZERS = {"when", "where"}


@dataclass
class Detection:
    """A construction candidate: canonical id + character span."""
    type: str
    start: int  # char offset, inclusive
    end: int    # char offset, exclusive


@dataclass
class RelativeClauseCandidate:
    """A relcl span with the provisional comma-heuristic definiteness.

    Qwen's semantic classification is authoritative; this label is the
    fallback when Qwen returns nothing for the span.
    """
    start: int
    end: int
    provisional_type: str  # defining_ / non_defining_relative_clause


def _char_span(tokens: list[Token]) -> tuple[int, int]:
    first = min(tokens, key=lambda t: t.idx)
    last = max(tokens, key=lambda t: t.idx)
    return first.idx, last.idx + len(last)


def _is_finite(token: Token) -> bool:
    return token.tag_ in FINITE_TAGS or "Fin" in token.morph.get("VerbForm")


def _classify_tense(verb: Token, auxes: list[Token]) -> str | None:
    """Map a verb group to one of the 12 tense ids, or None if out of scope."""
    modals = [a for a in auxes if a.tag_ == "MD"]
    future = any(a.lemma_.lower() in FUTURE_MODAL_LEMMAS for a in modals)
    if modals and not future:
        # can/must/would/... — a modal function, owned by the Qwen layer.
        return None

    if future:
        time = "future"
    else:
        finite = auxes[0] if auxes else verb
        if not _is_finite(finite):
            # Non-finite group: gerund ("instead of rewriting..."), bare
            # participle, infinitive, imperative. A bare VBG/VBN carries
            # Tense in its morph, so this guard must come before reading it.
            return None
        morph_tense = finite.morph.get("Tense")
        if finite.tag_ == "VBD" or "Past" in morph_tense:
            time = "past"
        elif finite.tag_ in ("VBZ", "VBP") or "Pres" in morph_tense:
            time = "present"
        else:
            return None

    aux_lemmas = [a.lemma_.lower() for a in auxes]
    continuous = verb.tag_ == "VBG" and "be" in aux_lemmas
    # Plain perfect needs a VBN head; the VBG case is perfect continuous
    # ("has been working"), where the VBN is the aux 'been'.
    perfect = "have" in aux_lemmas and (verb.tag_ == "VBN" or continuous)

    if perfect and continuous:
        return f"{time}_perfect_continuous"
    if perfect:
        return f"{time}_perfect"
    if continuous:
        return f"{time}_continuous"
    return f"{time}_simple"


def detect(doc: Doc) -> tuple[list[Detection], list[RelativeClauseCandidate]]:
    """Return (tense/passive detections, relative-clause candidates)."""
    detections: list[Detection] = []
    relative_clauses: list[RelativeClauseCandidate] = []

    for token in doc:
        if (
            token.pos_ in ("VERB", "AUX")
            and token.dep_ not in ("aux", "auxpass")
            and token.dep_ not in ADJECTIVAL_DEPS
        ):
            detections.extend(_analyze_verb_group(token))
        if token.dep_ == "relcl":
            candidate = _analyze_relative_clause(doc, token)
            if candidate is not None:
                relative_clauses.append(candidate)

    return detections, relative_clauses


def _is_semi_modal(verb: Token) -> bool:
    """True for 'be supposed to' / 'be going to' / 'used to' idiom heads."""
    idiom_tags = SEMI_MODAL_PARTICIPLES.get(verb.lemma_.lower())
    if not idiom_tags or verb.tag_ not in idiom_tags:
        return False
    return any(
        child.dep_ == "xcomp" and any(g.tag_ == "TO" for g in child.children)
        for child in verb.children
    )


def _analyze_verb_group(verb: Token) -> list[Detection]:
    auxes = sorted(
        (c for c in verb.children if c.dep_ in ("aux", "auxpass")),
        key=lambda t: t.i,
    )
    start, end = _char_span([verb, *auxes])

    if _is_semi_modal(verb):
        # Semi-modal idiom ("was supposed to start"): neither passive nor a
        # v1 tense target. Its to-infinitive complement is non-finite and
        # skips on its own.
        return []

    if any(a.dep_ == "auxpass" for a in auxes) and verb.tag_ == "VBN":
        # Passive verb group. v1 reports voice only; the underlying tense of
        # a passive group is not emitted separately.
        return [Detection("passive_voice", start, end)]

    tense = _classify_tense(verb, auxes)
    if tense is None:
        return []
    return [Detection(tense, start, end)]


def _has_relativizer(clause_head: Token) -> bool:
    for tok in clause_head.subtree:
        if tok.tag_ in ("WDT", "WP", "WP$") and tok.lower_ in RELATIVIZERS:
            return True
        if tok.tag_ == "WRB" and tok.lower_ in NOUN_ANCHORED_RELATIVIZERS:
            # Antecedent nominality is checked by the caller; a bare WRB
            # under a verb never reaches here as a relcl candidate.
            return True
    return False


def _analyze_relative_clause(
    doc: Doc, clause_head: Token
) -> RelativeClauseCandidate | None:
    """Build a candidate, or None when the relcl label is not a true
    relative clause (temporal advcl misparse, no noun antecedent, no
    recognizable relativizer)."""
    if clause_head.head.pos_ not in ("NOUN", "PROPN"):
        return None
    if not _has_relativizer(clause_head):
        return None
    tokens = list(clause_head.subtree)
    start, end = _char_span(tokens)
    first = min(tokens, key=lambda t: t.i)
    preceded_by_comma = first.i > 0 and doc[first.i - 1].text == ","
    provisional = (
        "non_defining_relative_clause" if preceded_by_comma
        else "defining_relative_clause"
    )
    return RelativeClauseCandidate(start, end, provisional)
