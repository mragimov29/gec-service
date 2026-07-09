"""Acceptance tests for the /constructions analyzer.

Each case is a dict:
    text              input sentence
    expect            [(type, source)] pairs that must be present;
                      source None accepts any source
    forbid_types      construction ids that must NOT appear
    forbid_spans      substrings that must NOT be the text of any construction
    forbid_categories categories that must be entirely absent
    span_contains     [(type, substring)]: a construction of that type must
                      exist whose text contains the substring (span coverage)

Every returned construction is also checked for offset integrity:
text[start:end] == construction.text.

Cases that exercise the Qwen layer need the remote Ollama server; they are
skipped (with a warning) when it is unreachable, so the spaCy-owned cases
still run offline.

Run:
    .venv/bin/python test_constructions.py
"""
import sys

CASES = [
    # ---- Regression: core detections must keep working ----
    {"text": "She has been working here for five years.",
     "expect": [("present_perfect_continuous", "spacy")]},
    {"text": "If I were rich, I would travel the world.",
     "expect": [("second_conditional", "qwen")]},
    {"text": "If she had studied, she would have passed.",
     "expect": [("third_conditional", "qwen")]},
    {"text": "You must submit the form by Friday.",
     "expect": [("modal_obligation", "qwen")]},
    {"text": "He said he was feeling tired.",
     "expect": [("reported_speech", "qwen")]},
    {"text": "The man who called you is my brother.",
     "expect": [("defining_relative_clause", None)]},
    {"text": "My car, which is red, is very fast.",
     "expect": [("non_defining_relative_clause", None)]},
    {"text": "I walked to the shop and bought milk.",
     "expect": [("past_simple", "spacy")],
     "forbid_categories": ["conditional", "modal", "reported_speech"]},

    # ---- Bug 1.1: non-finite -ing/-ed forms get no tense ----
    {"text": "instead of rewriting the study",
     "forbid_spans": ["rewriting"],
     "forbid_categories": ["tense"]},
    {"text": "I am interested in learning Spanish.",
     "expect": [("present_simple", "spacy")],
     "forbid_spans": ["learning"]},
    {"text": "She enjoys reading books.",
     "expect": [("present_simple", "spacy")],
     "forbid_types": ["present_continuous"],
     "forbid_spans": ["reading"]},
    {"text": "Swimming keeps me fit.",
     "expect": [("present_simple", "spacy")],
     "forbid_spans": ["Swimming"]},

    # ---- Bug 1.2: participial adjectives are not past_simple/passive ----
    {"text": "They are tired and frustrated.",
     "expect": [("present_simple", "spacy")],
     "forbid_types": ["past_simple", "passive_voice"],
     "forbid_spans": ["frustrated"]},
    {"text": "He gave me a broken phone.",
     "expect": [("past_simple", "spacy")],
     "forbid_types": ["passive_voice"],
     "forbid_spans": ["broken"]},
    {"text": "She is excited about the trip.",
     "expect": [("present_simple", "spacy")],
     "forbid_types": ["past_simple", "passive_voice"],
     "forbid_spans": ["excited"]},

    # ---- Bug 1.3: adverbial clauses are not relative clauses ----
    {"text": "I was sleeping when he arrived.",
     "expect": [("past_continuous", "spacy"), ("past_simple", "spacy")],
     "forbid_categories": ["relative_clause"]},
    {"text": "She left because she was tired.",
     "expect": [("past_simple", "spacy")],
     "forbid_categories": ["relative_clause"]},
    {"text": "The book that I bought yesterday is excellent.",
     "expect": [("defining_relative_clause", None)]},
    {"text": "This is the house where I grew up.",
     "expect": [("defining_relative_clause", None)]},

    # ---- Bug 1.4: semi-modal idioms are not passive/tense targets ----
    {"text": "He was supposed to call me yesterday.",
     "forbid_types": ["passive_voice"]},
    {"text": "I used to live in Baku.",
     "forbid_types": ["passive_voice"],
     "forbid_categories": ["relative_clause"]},

    # ---- Bug 2.1: passive is not reported speech ----
    {"text": "The house was built in 1990.",
     "expect": [("passive_voice", "spacy")],
     "forbid_types": ["reported_speech"],
     "needs_qwen": True},
    {"text": "The report was written by the intern.",
     "expect": [("passive_voice", "spacy")],
     "forbid_types": ["reported_speech"],
     "needs_qwen": True},
    {"text": "The car that was stolen last night belongs to my neighbor.",
     "expect": [("passive_voice", "spacy"),
                ("defining_relative_clause", None)],
     "forbid_types": ["reported_speech"],
     "needs_qwen": True},
    {"text": "She told me that she had finished the project.",
     "expect": [("reported_speech", "qwen"), ("past_perfect", "spacy")]},

    # ---- Bug 2.2: all modals, in every clause ----
    {"text": "It might rain later.",
     "expect": [("modal_possibility", "qwen")]},
    {"text": "You may leave now, but you must return by five.",
     "expect": [("modal_permission", "qwen"), ("modal_obligation", "qwen")]},
    {"text": "He must submit the form, or he might face consequences.",
     "expect": [("modal_obligation", "qwen"), ("modal_possibility", "qwen")]},
    {"text": "That must be the postman. You must wear a helmet here.",
     "expect": [("modal_deduction", "qwen"), ("modal_obligation", "qwen")]},

    # ---- Bug 2.3: mixed vs third conditional, inversion, full span ----
    {"text": "If I had taken that job, I would be rich now.",
     "expect": [("mixed_conditional", "qwen")],
     "forbid_types": ["third_conditional"]},
    {"text": "If you heat ice, it melts.",
     "expect": [("zero_conditional", "qwen")]},
    {"text": "Had I known, I would have come.",
     "expect": [("third_conditional", "qwen")],
     "span_contains": [("third_conditional", "Had I known"),
                       ("third_conditional", "would have come")]},
]


def needs_qwen(case) -> bool:
    if case.get("needs_qwen"):
        return True
    if any(src in ("qwen", "hybrid") for _, src in case.get("expect", [])):
        return True
    # Forbidding a Qwen-owned type/category only means something when the
    # Qwen layer actually ran.
    qwen_categories = {"conditional", "modal", "reported_speech"}
    if qwen_categories & set(case.get("forbid_categories", [])):
        return True
    return False


def run_case(analyzer, case) -> list[str]:
    """Return a list of failure messages (empty = pass)."""
    text = case["text"]
    result = analyzer.analyze(text)
    failures = []

    for c in result.constructions:
        if text[c.start:c.end] != c.text:
            failures.append(
                f"offset integrity: text[{c.start}:{c.end}]={text[c.start:c.end]!r} "
                f"!= {c.text!r} ({c.type})"
            )

    found = {(c.type, c.source) for c in result.constructions}
    found_types = {c.type for c in result.constructions}
    for exp_type, exp_source in case.get("expect", []):
        ok = (exp_type in found_types) if exp_source is None \
            else ((exp_type, exp_source) in found)
        if not ok:
            failures.append(
                f"expected ({exp_type}, {exp_source or 'any'}), got {sorted(found)}"
            )

    for forbidden in case.get("forbid_types", []):
        if forbidden in found_types:
            failures.append(f"forbidden type {forbidden!r} present")

    for span in case.get("forbid_spans", []):
        hits = [c.type for c in result.constructions if c.text == span]
        if hits:
            failures.append(f"forbidden span {span!r} emitted as {hits}")

    for category in case.get("forbid_categories", []):
        hits = [c.type for c in result.constructions if c.category == category]
        if hits:
            failures.append(f"forbidden category {category!r} present: {hits}")

    for ctype, fragment in case.get("span_contains", []):
        spans = [c.text for c in result.constructions if c.type == ctype]
        if not any(fragment in s for s in spans):
            failures.append(
                f"no {ctype} span containing {fragment!r}; spans: {spans}"
            )

    return failures


def main():
    from app.constructions_analyzer import ConstructionsAnalyzer

    print("Loading spaCy + Qwen constructions analyzer...")
    analyzer = ConstructionsAnalyzer()

    qwen_ok = analyzer.qwen.ping()
    if not qwen_ok:
        print(f"WARNING: Ollama unreachable at {analyzer.qwen.host} — "
              f"skipping qwen/hybrid cases\n")
        # Let the spaCy-owned cases run without the remote layer.
        analyzer.qwen.classify_sentence = lambda sentence: []

    passed = failed = skipped = 0
    for case in CASES:
        text = case["text"]
        if needs_qwen(case) and not qwen_ok:
            print(f"SKIP  {text}")
            skipped += 1
            continue
        failures = run_case(analyzer, case)
        if failures:
            failed += 1
            print(f"FAIL  {text}")
            for msg in failures:
                print(f"      - {msg}")
        else:
            passed += 1
            print(f"PASS  {text}")

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
