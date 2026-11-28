
from core import answer, warmup
from time import perf_counter

warmup()

questions = [
    ("What is Python?", True),
    ("Explain Python inheritance", True),
    ("What is logistic regression?", True),
    ("What is cross-validation?", True),
    ("Explain Python lists", True),
    ("What is a Python dictionary?", True),
    ("Explain feature scaling", True),
    ("How to cook pizza?", False),
    ("What is today's weather?", False),
    ("Who is the president of India?", False),
]

passed = 0

for question, expected in questions:

    start = perf_counter()

    try:
        result = answer(
            question,
            size=120,
            method="dense",
            use_cache=False
        )

        response = result["answer"]

        answered = (
            "insufficient evidence" not in response.lower()
            and bool(result.get("sources"))
        )

        success = answered == expected
        passed += int(success)

        elapsed = perf_counter() - start

        print("\n" + "=" * 60)
        print("Question:", question)
        print("Expected:", "ANSWER" if expected else "REFUSE")
        print("Response:", response)
        print("Latency:", round(elapsed, 2), "seconds")
        print("Result:", "PASS" if success else "FAIL")

    except Exception as error:
        print("ERROR:", question, error)

print("\n" + "=" * 60)
print(f"Passed: {passed}/{len(questions)}")
print(f"Pass rate: {passed / len(questions) * 100:.2f}%")
