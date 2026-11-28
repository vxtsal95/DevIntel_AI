
import json
import time
import argparse
from collections import Counter
from core import answer, DATA


REFUSAL = "Insufficient evidence in the knowledge base."

TEST_CASES = [
    # Valid questions
    ("What is logistic regression?", "answer", "in_scope"),
    ("What is a Python list?", "answer", "in_scope"),
    ("Explain Python dictionaries.", "answer", "in_scope"),
    ("What is cross-validation?", "answer", "in_scope"),
    ("What is feature scaling?", "answer", "in_scope"),
    ("What is a Python class?", "answer", "in_scope"),
    ("Explain Python exception handling.", "answer", "in_scope"),
    ("What is linear regression?", "answer", "in_scope"),
    ("Explain standardization in machine learning.", "answer", "in_scope"),
    ("What is a confusion matrix?", "answer", "in_scope"),

    # Out-of-scope questions
    ("How to make pizza?", "refuse", "out_of_scope"),
    ("What is today's weather?", "refuse", "out_of_scope"),
    ("Who is the president of India?", "refuse", "out_of_scope"),
    ("What is the price of gold today?", "refuse", "out_of_scope"),
    ("How to book a flight ticket?", "refuse", "out_of_scope"),

    # Unsupported technical questions
    ("What is Python's magic_predict function?", "refuse", "unsupported"),
    ("What is the accuracy of my private ML model?", "refuse", "unsupported"),
    ("What is the secret API key of scikit-learn?", "refuse", "unsupported"),
    ("What is the training dataset of my private model?", "refuse", "unsupported"),
    ("Explain sklearn's quantum_magic_classifier.", "refuse", "unsupported"),
]


def run_tests(configurations):

    results = []

    for method, size in configurations:

        print("\n" + "=" * 60)
        print(f"Method: {method} | Chunk size: {size}")
        print("=" * 60)

        for question, expected, category in TEST_CASES:

            start = time.perf_counter()

            try:
                response = answer(
                    question,
                    size=size,
                    method=method,
                    use_cache=False
                )

                text = str(response.get("answer", "")).strip()
                sources = response.get("sources") or []

                refused = text.casefold() == REFUSAL.casefold()

                if refused:
                    actual = "refuse"
                elif text:
                    actual = "answer"
                else:
                    actual = "error"

                if expected == "answer":
                    passed = (
                        actual == "answer"
                        and len(sources) > 0
                    )
                else:
                    passed = (
                        actual == "refuse"
                        and len(sources) == 0
                    )

                error = None

            except Exception as exc:

                text = ""
                sources = []
                actual = "error"
                passed = False
                error = str(exc)

            elapsed = round(
                time.perf_counter() - start, 2
            )

            result = {
                "question": question,
                "category": category,
                "method": method,
                "chunk_size": size,
                "expected": expected,
                "actual": actual,
                "status": "PASS" if passed else "FAIL",
                "response_time": elapsed,
                "source_count": len(sources),
                "sources": sources,
                "answer": text,
                "error": error
            }

            results.append(result)

            print(
                f"[{result['status']}] "
                f"{question}"
            )

            print(
                f"Expected: {expected} | "
                f"Actual: {actual} | "
                f"Sources: {len(sources)} | "
                f"Time: {elapsed}s"
            )

            if not passed:
                print(f"Response: {text}")
                print(f"Error: {error}")

    return results


def generate_report(results):

    total = len(results)

    passed = sum(
        r["status"] == "PASS"
        for r in results
    )

    false_refusals = sum(
        r["expected"] == "answer"
        and r["actual"] == "refuse"
        for r in results
    )

    false_acceptances = sum(
        r["expected"] == "refuse"
        and r["actual"] == "answer"
        for r in results
    )

    errors = sum(
        r["actual"] == "error"
        for r in results
    )

    category_summary = {}

    for category in [
        "in_scope",
        "out_of_scope",
        "unsupported"
    ]:

        rows = [
            r for r in results
            if r["category"] == category
        ]

        category_summary[category] = {
            "total": len(rows),
            "passed": sum(
                r["status"] == "PASS"
                for r in rows
            ),
            "failed": sum(
                r["status"] == "FAIL"
                for r in rows
            )
        }

    report = {
        "total_tests": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(
            passed / total * 100, 2
        ),
        "false_refusals": false_refusals,
        "false_acceptances": false_acceptances,
        "execution_errors": errors,
        "average_response_time": round(
            sum(r["response_time"] for r in results)
            / total, 2
        ),
        "category_summary": category_summary,
        "status": "PASS" if passed == total else "FAIL",
        "results": results
    }

    report_path = DATA / "rag_test_report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n========== FINAL RAG TEST REPORT ==========")

    summary = {
        k: v for k, v in report.items()
        if k != "results"
    }

    print(json.dumps(summary, indent=4))

    print(f"\nReport saved: {report_path}")

    if passed == total:
        print("\nALL RAG TESTS PASSED")
    else:
        print("\nSOME RAG TESTS FAILED")

    return passed == total


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full",
        action="store_true",
        help="Test all retrieval configurations"
    )

    args = parser.parse_args()

    configurations = (
        [
            ("dense", 120),
            ("dense", 220),
            ("bm25", 120),
            ("bm25", 220)
        ]
        if args.full
        else [("dense", 120)]
    )

    results = run_tests(configurations)

    success = generate_report(results)

    raise SystemExit(0 if success else 1)
