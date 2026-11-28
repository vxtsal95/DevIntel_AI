# DevIntel AI | 20-hour execution plan
Retrospective proposed plan aligned with the assessment; not a record of actual hours spent.

| Day | Activity | Hours | Output |
|---|---|---:|---|
| 1 | Requirements, assumptions and priorities | 2 | Acceptance criteria |
| 1 | Collection, cleaning and dataset preparation | 2 | Cached documents and chunks |
| 1 | Architecture and database design | 2 | HLD, LLD, diagrams |
| 1 | Core ingestion and retrieval implementation | 4 | Dense/BM25 indexes |
| 2 | LLM, classifier integration, cache and UI | 3 | Working MVP |
| 2 | Training and experiments | 3 | Metrics, labelled data and cache study |
| 2 | Testing and debugging | 2 | Test results and error analysis |
| 2 | Documentation and demo | 2 | Repository and presentation |
| | Total | 20 | |

## Priorities
P0: repeatable ingestion, retrieval, grounded answer/refusal, citations, UI, trained classifier and required evaluation evidence. Deal-breakers: missing source traceability, inability to run, unsupported answers or absent mandatory experiments.
P1: latency optimization, robust retries, cache safety and comprehensive tests. Exact and semantic caching remain required deliverables, even if optimization is deferred.
P2: hybrid retrieval, streaming responses, persistent conversation history, production authentication and deployment.

## Risks and mitigation
| Risk | Mitigation |
|---|---|
| DNS or unavailable documentation | Cache HTML; fail clearly if source unavailable |
| CPU inference latency | Small quantized LLM, local embeddings, warmup, cache, timing logs |
| Classifier false negatives | Advisory prediction; evidence gate and reviewed scope tests |
| Incorrect or irrelevant quotations | Verify source substring; review relevance separately |
| Poor retrieval | Compare sizes and methods; alternate chunk retry |
| Unsafe cache reuse | Version keys, conservative equivalence checks, hard-negative pairs |
| Limited evaluation time | Fixed labelled set, reproducible scripts, disclose incomplete runs |

## Demo strategy
Show architecture, ingestion and deduplication, a supported query with source, an unsupported query, retrieval settings, repeated query cache, measured results and limitations. Reserve time for panel questions and code walkthrough. Do not present unmeasured metrics as results.
