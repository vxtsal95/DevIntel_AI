# DevIntel AI | Requirements and assumptions
Task 1 — Enterprise Knowledge Intelligence

## Objective
Deliver a local RAG MVP answering questions from indexed Python and scikit-learn documentation, with traceable citations and explicit refusal when evidence is insufficient.

## Functional requirements
| ID | Requirement | Acceptance check |
|---|---|---|
| F01 | Repeatable web ingestion, cleaning, SHA-256 deduplication, metadata | Run twice; compare unique IDs and counts |
| F02 | 120/220-word chunks, 20-word overlap, normalized embeddings, ChromaDB | Both collections populated; source URLs preserved |
| F03 | Dense and BM25 retrieval, context construction and local LLM | Relevant passages returned for known questions |
| F04 | Grounded answers and citations; unsupported-query refusal | Verify quotation and source; test out-of-domain queries |
| F05 | Train scope classifier | Held-out precision, recall, F1 and confusion matrix |
| F06 | Retrieval experiments | Four configurations; Recall@5, MRR@5, nDCG@5 |
| F07 | Answer evaluation | 30–50 labelled triples; human and LLM judge comparison |
| F08 | Exact and semantic cache | Exact repeat and paraphrase tests; reject materially different queries |
| F09 | Streamlit UI | Submit, answer, citations, refusal and settings |

## Non-functional requirements and proposed targets
- Reliability: no duplicate IDs after repeat ingestion; no unsupported claims in reviewed test answers.
- Performance: proposed warm uncached median <=25 s, exact cache <=1 s; measure p50/p95 on identical questions and hardware.
- Reproducibility: record package versions, model revision, dataset provenance, random seed and settings.
- Privacy: local inference; do not commit credentials or private queries; restrict access to local cache.
- Maintainability: modular functions, logging, exception handling and tests.

## Assumptions and dependencies
Public documentation is accessible during initial ingestion; cached HTML enables later offline ingestion. Python environment, local MiniLM weights, both Chroma collections and a running OpenAI-compatible Qwen server are available. English technical questions only; no live web answering. Classifier artifact is optional at runtime but training is mandatory for assessment. CPU and storage constrain model size.

## Scope boundaries and acceptance
No enterprise authentication, distributed deployment or model fine-tuning beyond scope classifier. Proposed acceptance: all four retrieval experiments reported; 40 reviewed examples; all critical unit tests pass; supported demo questions answered with correct citations and unsupported questions refused. These are targets, not achieved results. Current normalized-query cache is not general paraphrase caching; extend and evaluate before claiming full compliance.

Source: assessment PDF, Task 1 pp. 2–8 and shared requirements pp. 20–26; shared core.py and app.py.
