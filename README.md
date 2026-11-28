# DevIntel AI

**Task 1 — Enterprise Knowledge Intelligence: RAG-Based Knowledge Q&A System**  
Data Science & Generative AI Internship Technical Assessment

## 1. Overview

DevIntel AI is a local, evidence-based technical knowledge assistant for Python and scikit-learn documentation. It retrieves relevant passages, uses a local language model to select grounded answers, returns source citations and refuses questions when sufficient evidence is unavailable.

The MVP supports dense and BM25 retrieval, 120- and 220-word chunks, an in-scope/out-of-scope classifier, SQLite response caching, a Streamlit chat interface and an optional FastAPI endpoint. Semantic caching is experimental and should remain disabled until its equivalence guard is validated.

## 2. Technology stack

| Component | Technology |
|---|---|
| Language | Python 3.12 (Windows development environment) |
| Interface | Streamlit |
| Optional API | FastAPI, Uvicorn |
| Ingestion | Requests, BeautifulSoup, SHA-256 deduplication |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Dense retrieval | ChromaDB, normalized embeddings |
| Sparse retrieval | BM25 (rank-bm25) |
| Classifier | TF-IDF + Logistic Regression (scikit-learn) |
| Generation | Qwen2.5-1.5B-Instruct, Q4_K_M GGUF, llama.cpp |
| Cache | SQLite |
| Testing | pytest and integration scripts |

## 3. Project structure

```text
devintel/
├── app.py                    # Streamlit interface
├── api.py                    # Optional REST endpoint
├── core.py                   # Ingestion, retrieval, generation and caching
├── grounding.py              # Evidence selection and verification
├── train.py                  # Classifier training
├── evaluate.py               # Retrieval and answer evaluation
├── review.py                 # Human review and judge agreement
├── cache_experiment.py       # Semantic cache experiments
├── test_ingestion.py         # Repeatable ingestion test
├── test_rag.py               # RAG regression tests
├── requirements.txt
├── .streamlit/config.toml
├── data/                     # Datasets, indexes and experiment results
├── models/                   # Local model files (download separately)
├── tests/                    # Unit tests
├── docs/                     # Design and experiment documentation
└── README.md
```

## 4. Prerequisites

- Windows 10/11 and PowerShell (commands below use Windows syntax).
- Python 3.12, pip and Git (Git is optional for ZIP installation).
- A compatible llama.cpp Windows build containing `llama-server.exe`.
- Sufficient disk space and RAM for the GGUF model, embedding model and indexes. CPU inference is supported; latency depends on hardware.
- Internet access for first-time dependency/model downloads and document ingestion. Subsequent inference can run locally.

## 5. Installation

Extract the submitted repository or clone it using its actual repository URL. Open PowerShell in the directory containing `app.py` and `requirements.txt`.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install python-dotenv huggingface_hub
```

If activation is blocked, use `Set-ExecutionPolicy -Scope Process Bypass` for the current terminal only, then activate again. Alternatively run commands with `.\.venv\Scripts\python.exe`.

Record the actual installed dependency versions for reproducibility:

```powershell
python -m pip freeze > installed_versions.txt
```

### Download the embedding model

The backend loads embeddings with `local_files_only=True`. Download the model before running ingestion or starting the UI:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', local_dir='models/all-MiniLM-L6-v2')"
```

### Set up the local LLM

Download a compatible llama.cpp release from https://github.com/ggml-org/llama.cpp/releases and extract it, for example into `tools/llama.cpp/`.

Download the Q4_K_M GGUF variant of Qwen2.5-1.5B-Instruct from https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF and place the file in `models/`. Use its actual filename in the command below (rename only if necessary).

In a separate PowerShell terminal at the project root:

```powershell
.\tools\llama.cpp\llama-server.exe -m .\models\qwen2.5-1.5b-instruct-q4_k_m.gguf --alias qwen2.5 --host 127.0.0.1 --port 8080 -c 4096
```

Keep this terminal running. Verify connectivity in the application terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/models
```

## 6. Configuration

Create `.env` at the project root (do not commit private credentials). These are conservative starting settings, not a claim of optimized thresholds:

```ini
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_MODEL=qwen2.5
LLM_MAX_TOKENS=180
ENABLE_CLASSIFIER=true
EVIDENCE_THRESHOLD=0.35
ENABLE_SEMANTIC_CACHE=false
CACHE_THRESHOLD=0.97
REFRESH_DOCS=false
OFFLINE_INGEST=false
```

The optional `python-dotenv` dependency loads this file. Existing PowerShell environment variables may override its values. Enable semantic caching only after validating the production guard and selecting a threshold from measured results. After all HTML sources have been cached, `OFFLINE_INGEST=true` allows offline rebuilding.

Ensure `.streamlit/config.toml` contains only one `[server]` section:

```toml
[server]
fileWatcherType = "none"
runOnSave = false
headless = true

[browser]
gatherUsageStats = false
```

## 7. Build the knowledge base and train the classifier

```powershell
python core.py
python train.py
```

The first command downloads or reuses cached documentation, cleans and deduplicates it, creates both chunk sizes and builds vector indexes. The second trains the classifier from `data/classifier.csv`, selects a logistic regression configuration using validation scores and saves the model and metrics. Preserve `data/evaluation.csv` separately from training data. For reproducible experiments, preserve the source snapshots and dataset versions used in the run.

## 8. Run the application

```powershell
python -m streamlit run app.py --server.fileWatcherType none
```

Open http://localhost:8501. Select Dense retrieval and 120-word chunks as the initial configuration. Ask a technical question, inspect the supporting citations and observe the response time. The cache toggle controls response reuse.

Optional REST API (separate terminal with the virtual environment activated):

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json' -Body '{"question":"What is Python?"}'
```

## 9. Testing and evaluation

Run from the project root with the LLM server running:

```powershell
python test_ingestion.py
python -m pytest tests -v --junitxml=data/unit_test_results.xml
python test_rag.py
python test_rag.py --full
python evaluate.py
python cache_experiment.py
```

The evaluation compares both chunk sizes and retrieval methods using Recall@5, MRR@5 and nDCG@5. The updated evaluator also records answer faithfulness, relevance, hallucination, citation correctness, latency and five lowest-scoring answers. Judge errors must be reported separately, not treated as successful scores.

### Human review

Back up any existing `data/human_review.csv` before regenerating it; the review script will not overwrite it. Run:

```powershell
python review.py
start data\human_review.csv
```

Independently review each answer against its expected answer and cited evidence. Enter binary scores for faithfulness, relevance, hallucination (1 means unsupported claims are present), and citation correctness. Save the CSV, then run:

```powershell
python review.py --compare
```

Report paired counts, agreement, disagreements and potential judge bias. Do not label AI-generated scores as human judgments.

### Result files

| File under `data/` | Purpose |
|---|---|
| `ingestion_test_report.json` | Ingestion consistency |
| `classifier_results.json` | Classifier metrics |
| `retrieval_results.json`, `retrieval_results.csv` | Retrieval comparison |
| `answer_results.json` | Answers, evidence and judge scores |
| `answer_quality_summary.json` | Quality metrics (updated evaluator) |
| `error_analysis.csv` | Five lowest-scoring answers (updated evaluator) |
| `cache_experiments.json` | Cache threshold comparison |
| `human_review.csv`, `judge_agreement.json` | Human review and agreement |
| `rag_test_report.json`, `unit_test_results.xml` | Regression and unit tests |

## 10. Demonstration

| Question or action | Expected behavior |
|---|---|
| What is Python? | Grounded answer with citations |
| Explain Python inheritance | Relevant answer with supporting evidence |
| What is logistic regression? | Grounded technical answer |
| What is today's weather? | Refusal |
| Explain Python's magic_predict function | Refusal for unsupported API |
| Repeat an identical supported question | Exact cache hit when enabled |
| Switch chunk size or retrieval method | New configuration used |

These are expected behaviors, not guarantees that every case currently passes.

## 11. Recorded experimental baseline

The latest supplied result archive records 12 documents, 747 chunks of 120 words, 375 chunks of 220 words and a passing ingestion test. The 40-question retrieval experiment produced:

| Chunk size | Method | Recall@5 | MRR@5 | nDCG@5 |
|---:|---|---:|---:|---:|
| 120 | BM25 | 0.8500 | 0.6850 | 0.7265 |
| 120 | Dense | 0.8750 | 0.6946 | 0.7401 |
| 220 | BM25 | 0.8500 | 0.6900 | 0.7296 |
| 220 | Dense | 0.8750 | 0.6225 | 0.6863 |

Dense/120 achieved the highest nDCG in that run. The recorded RAG regression result was 17/20; three unsupported questions were incorrectly answered. The classifier test set contained only two samples, so its perfect test score is not evidence of generalization. Human agreement and final cache guard validation remain pending in the supplied results. Replace this baseline with newly verified measurements after rerunning the updated code.

## 12. Data sources, models and licensing

- Python tutorial: https://docs.python.org/3/tutorial/ — eight indexed pages covering introduction, control flow, data structures, modules, errors, classes and standard library topics (including the tutorial overview). See https://docs.python.org/3/license.html for applicable documentation terms.
- Scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html — linear models, model evaluation, preprocessing and cross-validation. See https://github.com/scikit-learn/scikit-learn/blob/main/COPYING for licensing information.
- Embedding model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0).
- Generation model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF (Apache-2.0 for this model variant).
- Inference runtime: https://github.com/ggml-org/llama.cpp (MIT).

Record the exact downloaded model revisions, llama.cpp build and package versions from the execution environment. Retain upstream notices and check source redistribution terms before publishing cached documents or model files. No new project-wide licence is asserted here.

## 13. Troubleshooting

| Problem | Resolution |
|---|---|
| Connection refused on port 8080 | Start llama-server and check `/v1/models` |
| llama-server not recognized | Use the full executable path |
| Embedding model not found | Download it into `models/all-MiniLM-L6-v2` |
| Missing Python module | Activate the correct virtual environment and reinstall requirements |
| Duplicate `[server]` TOML section | Merge settings into one section |
| File watcher buffer overflow | Use `--server.fileWatcherType none` |
| Incorrect refusal or unsupported answer | Inspect retrieval, classifier, evidence validation and grounding logs |
| Judge JSON errors | Use the updated retry-enabled evaluator; inspect failed responses |
| DNS or download error | Check connectivity or use complete cached HTML in offline mode |

## 14. Limitations and AI assistance

The knowledge base covers selected documentation, not arbitrary technical or private information. Small local models can select irrelevant evidence or produce malformed structured output. Similarity alone does not establish answerability or query equivalence. The classifier and cache require further validation; evaluation scores are dataset-dependent. Rebuilding against changing documentation can alter results.

ChatGPT was used to assist with implementation, debugging, evaluation scripts and documentation. Experimental measurements must come from actual executions; human review must be performed independently. See `docs/` for requirements, execution plan, technical design, diagrams and the final experiment report when available.
