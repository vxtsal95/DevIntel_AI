
import os
import json
import time
import hashlib

os.environ["REFRESH_DOCS"] = "false"

from core import ingest, client, DATA, chunks


def check(condition, message):
    if not condition:
        raise AssertionError(message)

    print(f"[PASS] {message}")


def snapshot():
    docs = json.loads(
        (DATA / "documents.json").read_text(
            encoding="utf-8"
        )
    )

    check(len(docs) > 0, "Documents available")

    doc_ids = [doc["id"] for doc in docs]

    check(
        len(doc_ids) == len(set(doc_ids)),
        "No duplicate documents"
    )

    check(
        all(
            doc.get("url")
            and doc.get("title")
            and doc.get("id")
            and doc.get("text")
            for doc in docs
        ),
        "Document metadata preserved"
    )

    result = {
        "document_count": len(docs),
        "document_ids": sorted(doc_ids),
        "collections": {}
    }

    for size in (120, 220):

        name = f"kb_{size}"
        collection = client().get_collection(name)

        records = collection.get(
            include=["documents", "metadatas"]
        )

        ids = records["ids"]
        texts = records["documents"]
        metadata = records["metadatas"]

        expected = chunks(docs, size)

        check(
            len(ids) > 0,
            f"{name}: chunks available"
        )

        check(
            len(ids) == len(set(ids)),
            f"{name}: unique chunk IDs"
        )

        hashes = [
            hashlib.sha256(
                text.encode()
            ).hexdigest()
            for text in texts
        ]

        check(
            len(hashes) == len(set(hashes)),
            f"{name}: no duplicate chunk content"
        )

        check(
            set(ids) == {
                row["id"] for row in expected
            },
            f"{name}: all expected chunks stored"
        )

        check(
            all(
                item
                and item.get("url")
                and item.get("title")
                for item in metadata
            ),
            f"{name}: metadata preserved"
        )

        result["collections"][name] = {
            "count": collection.count(),
            "ids": sorted(ids),
            "content_hashes": sorted(hashes),
            "records": sorted(
                [
                    {
                        "id": chunk_id,
                        "text": text,
                        "metadata": meta
                    }
                    for chunk_id, text, meta
                    in zip(ids, texts, metadata)
                ],
                key=lambda item: item["id"]
            )
        }

    return result


def test_repeatable_ingestion():

    start = time.perf_counter()

    print("\n========== FIRST INGESTION ==========")

    ingest()
    first = snapshot()

    print("\n========== SECOND INGESTION ==========")

    ingest()
    second = snapshot()

    print("\n========== COMPARISON ==========")

    check(
        first == second,
        "Repeated ingestion produces identical records"
    )

    elapsed = round(
        time.perf_counter() - start, 2
    )

    report = {
        "test": "Repeatable ingestion",
        "status": "PASS",
        "document_count": second["document_count"],
        "chunks_120": second["collections"]["kb_120"]["count"],
        "chunks_220": second["collections"]["kb_220"]["count"],
        "duplicate_documents": 0,
        "duplicate_chunks": 0,
        "execution_time_seconds": elapsed
    }

    report_path = DATA / "ingestion_test_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n========== FINAL RESULT ==========")
    print(json.dumps(report, indent=4))
    print("\nALL INGESTION TESTS PASSED")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    test_repeatable_ingestion()
