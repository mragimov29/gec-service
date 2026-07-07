"""Map ERRANT error type codes to categories and human-readable descriptions.

ERRANT codes look like "R:VERB:TENSE" — operation prefix (M=missing,
R=replacement, U=unnecessary) followed by the error type.
"""

# ERRANT main type -> (category, noun phrase for humans)
_TYPE_INFO = {
    "ADJ": ("adjective", "adjective"),
    "ADJ:FORM": ("adjective", "adjective form (comparative/superlative)"),
    "ADV": ("adverb", "adverb"),
    "CONJ": ("conjunction", "conjunction"),
    "CONTR": ("contraction", "contraction"),
    "DET": ("article", "article or determiner"),
    "MORPH": ("morphology", "word form (wrong part of speech)"),
    "NOUN": ("noun", "noun"),
    "NOUN:INFL": ("noun", "noun inflection"),
    "NOUN:NUM": ("agreement", "noun number (singular/plural)"),
    "NOUN:POSS": ("noun", "possessive form"),
    "ORTH": ("orthography", "capitalization or spacing"),
    "OTHER": ("other", "phrasing"),
    "PART": ("particle", "particle (e.g. infinitive 'to')"),
    "PREP": ("preposition", "preposition"),
    "PRON": ("pronoun", "pronoun"),
    "PUNCT": ("punctuation", "punctuation"),
    "SPELL": ("spelling", "spelling"),
    "VERB": ("verb", "verb choice"),
    "VERB:FORM": ("verb", "verb form (gerund/infinitive/participle)"),
    "VERB:INFL": ("verb", "verb inflection"),
    "VERB:SVA": ("agreement", "subject-verb agreement"),
    "VERB:TENSE": ("verb", "verb tense"),
    "WO": ("word_order", "word order"),
}

_OP_TEMPLATES = {
    "M": "Missing {}",
    "R": "Incorrect {}",
    "U": "Unnecessary {}",
}

# Overrides where the generic template reads awkwardly
_OVERRIDES = {
    "R:SPELL": "Spelling mistake",
    "R:ORTH": "Incorrect capitalization or spacing",
    "R:VERB:SVA": "Subject-verb agreement error",
    "R:VERB:TENSE": "Incorrect verb tense",
    "R:WO": "Incorrect word order",
    "R:MORPH": "Wrong word form",
    "R:NOUN:NUM": "Incorrect noun number (singular/plural)",
    "M:DET": "Missing article",
    "U:DET": "Unnecessary article",
}


def describe(errant_type: str) -> dict:
    """Return {"type", "category", "human_readable"} for an ERRANT code."""
    op, _, main = errant_type.partition(":")
    if main == "" and op in ("UNK",):
        return {"type": errant_type, "category": "other", "human_readable": "Unclassified correction"}
    category, noun = _TYPE_INFO.get(main, ("other", "text"))
    if errant_type in _OVERRIDES:
        human = _OVERRIDES[errant_type]
    else:
        template = _OP_TEMPLATES.get(op, "Incorrect {}")
        human = template.format(noun)
    return {"type": errant_type, "category": category, "human_readable": human}
