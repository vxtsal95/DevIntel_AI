# DevIntel AI | Technical documentation
## Overview
Local technical Q&A over Python and scikit-learn documentation. The shared implementation uses extractive LLM generation: Qwen selects a quotation rather than freely composing an answer. This improves traceability but may reduce completeness and relevance.

## Technology decisions
| Component | Selection and rationale | Trade-off / alternative |
|---|---|---|
| Ingestion | Requests + BeautifulSoup; lightweight HTML extraction | Layout changes; Scrapy for larger crawls |
| Embeddings | Sentence Transformers all-MiniLM-L6-v2; compact CPU encoder | Domain ambiguity; larger encoders cost more |
| Vector store | ChromaDB persistent cosine collections | Local deployment; FAISS plus metadata store alternative |
| Keyword retrieval | rank_bm25 BM25Okapi | Lexical mismatch; hybrid search alternative |
| LLM | Qwen2.5 1.5B Instruct, local llama.cpp endpoint (reported setup) | Limited reasoning; larger model or hosted API alternative |
| Classifier | TF-IDF + logistic regression (reported training approach) | Small dataset and lexical bias; cross-encoder alternative |
| Cache | SQLite; simple persistent key/value records | Limited concurrent writes; PostgreSQL alternative |
| UI | Streamlit; rapid Python MVP | Session-local chat; React/FastAPI alternative |

## Implementation
Ingestion fetches 12 configured documentation URLs, caches HTML, extracts main text, hashes documents and chunks, preserves URL/title, and rebuilds cosine collections for both sizes. Runtime uses precomputed vectors, local encoder, cached resources and a single question embedding. Classifier predictions are advisory in the latest shared backend. Dense similarity gate defaults to 0.35; alternate chunk size and extraction retry can recover some false refusals. JSON source/quote output is checked against normalized retrieved text; citations are validated before caching. Quotation presence alone does not establish relevance.

## Configuration and execution
From project root, activate the Python environment and install requirements. Download MiniLM once to models/all-MiniLM-L6-v2. Start the local Qwen server with the correct GGUF path, port 8080 and alias qwen2.5. Set LLM_BASE_URL=http://127.0.0.1:8080/v1, LLM_MODEL=qwen2.5, ENABLE_CLASSIFIER=true, EVIDENCE_THRESHOLD=0.35, CACHE_THRESHOLD=0.97, LLM_MAX_TOKENS=180. Run `python core.py` to ingest (OFFLINE_INGEST=true requires all cached HTML). Run `python -m streamlit run app.py --server.fileWatcherType none`. Preserve the actual training and evaluation commands in README once verified.

## Evaluation and limitations
Use held-out labelled passages to compare four retrieval configurations without fallback; separately evaluate end-to-end fallback. Record classifier precision/recall/F1 and confusion matrix. Review 30–50 question/answer/passage triples; compare human and LLM labels. Test paraphrases and hard negatives for cache threshold selection. Current cache only considers normalized-identical questions for semantic reuse; genuine paraphrase support remains incomplete. Latest refusal fix has not been runtime verified. Two observed latencies (149.3 s answer, 18.05 s refusal) are not comparable benchmarks.

## Provenance and disclosure
Sources: https://docs.python.org/3/tutorial/ and https://scikit-learn.org/stable/modules/. Record actual fetched versions, access dates, documentation licenses, model revisions and installed package versions from the local environment before submission. ChatGPT assisted code troubleshooting and documentation drafting; candidate must review and understand all submitted material. No credentials should be committed.
