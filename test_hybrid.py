"""End-to-end test of the hybrid GEC pipeline.

Initializes both models, runs an error-dense test text through the pipeline
and prints summary tables: errors per model and per category.

Run:
    .venv/bin/python test_hybrid.py
"""
import json
import sys
import time
from collections import Counter

TEST_TEXT = (
    "After I finish my homework, I go home yesterday. "
    "She don't like to going to school in Monday mornings. "
    "The informations was very helpful for we. "
    "He have three childs and each of them are very smart. "
    "I am agree with you opinion about this problem. "
    "We discussed about the plan on last meeting. "
    "i want to correcting my mistakes becuase it is important."
)


def fmt_row(cols, widths):
    return "  ".join(str(c).ljust(w) for c, w in zip(cols, widths))


def main():
    print("Initializing pipeline (GECToR local + Qwen remote)...")
    t0 = time.perf_counter()
    from app.pipeline import HybridPipeline

    pipeline = HybridPipeline()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s")

    if not pipeline.qwen.ping():
        print(f"ERROR: Ollama not reachable at {pipeline.qwen.host}", file=sys.stderr)
        sys.exit(1)

    print(f"\nOriginal text:\n  {TEST_TEXT}\n")
    result = pipeline.diagnose(TEST_TEXT)

    print(f"GECToR correction:\n  {result['corrections']['gector']}\n")
    print(f"Qwen correction:\n  {result['corrections']['qwen']}\n")

    errors = result["errors"]
    stats = result["stats"]

    print("=" * 78)
    print("ERRORS FOUND")
    print("=" * 78)
    widths = (16, 16, 14, 16, 30)
    print(fmt_row(("original", "correction", "found_by", "type", "description"), widths))
    print("-" * 78)
    for e in errors:
        print(fmt_row((
            repr(e["original"]),
            repr(e["correction"]),
            "+".join(e["found_by"]),
            e["type"],
            e["human_readable"],
        ), widths))

    print()
    print("=" * 40)
    print("SUMMARY BY MODEL")
    print("=" * 40)
    print(f"  Total unique errors : {stats['total_errors']}")
    print(f"  Found by GECToR     : {stats['found_by_gector']}")
    print(f"  Found by Qwen       : {stats['found_by_qwen']}")
    print(f"  Found by both       : {stats['found_by_both']}")
    print(f"  GECToR only         : {stats['found_by_gector'] - stats['found_by_both']}")
    print(f"  Qwen only           : {stats['found_by_qwen'] - stats['found_by_both']}")

    print()
    print("=" * 40)
    print("SUMMARY BY CATEGORY")
    print("=" * 40)
    by_cat = Counter(e["category"] for e in errors)
    for cat, n in by_cat.most_common():
        sources = {s for e in errors if e["category"] == cat for s in e["found_by"]}
        print(f"  {cat.ljust(14)} {str(n).rjust(3)}   ({', '.join(sorted(sources))})")

    print()
    print("=" * 40)
    print("TIMING")
    print("=" * 40)
    for k, v in result["timing"].items():
        print(f"  {k.ljust(10)} {v}s")

    with open("last_test_result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("\nFull JSON written to last_test_result.json")


if __name__ == "__main__":
    main()
