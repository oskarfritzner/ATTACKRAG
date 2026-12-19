# AttackRAG

A student project to build a retrieval-augmented generation (RAG) system using
2025–2026 cybersecurity threat intelligence.

## Planned pipeline

Documents → chunks → embeddings and FAISS HNSW index → dense and BM25 retrieval
→ rank fusion and re-ranking → guarded context → LLM answer with citations.

## Team

| Member | Files | Work |
| --- | --- | --- |
| 1 | `src/ingest.py` | Parse PDF, JSON/STIX, YAML, Markdown/HTML; extract metadata and chunk documents |
| 2 | `src/indexer.py`, `src/retriever.py` | Embeddings, indexing, hybrid retrieval, fusion, and re-ranking |
| 3 | `src/guardrails.py`, `tests/red_team.py` | Context ordering, citations, refusal, and prompt injection defense |
| 4 | `src/evaluate.py`, `main.py` | CLI, benchmarks, evaluation, and result export |

Agree on interfaces before connecting components. The shared dataclasses in
`src/models.py` are `DocumentChunk`, `RetrievedChunk`, `BenchmarkQuestion`,
and `RAGResponse`.

## Structure

- `data/`: raw documents, processed chunks, and indexes.
- `src/`: shared models and component files.
- `tests/`: component and red-team tests.
- `benchmarks/`: question files, currently empty.
- `reports/`: evaluation report and results.
- `main.py`: future CLI entry point.

## Setup

Install Python 3.11 and run from the project directory:

```sh
# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your own values in `.env`; never commit credentials. Provider integration is
not implemented. Run `python -m pytest` for tests; the existing component tests
are skipped until implemented.

## Collaboration

Use individual branches and commits, then open pull requests for review.
Keep credentials, large datasets, indexes, and generated results out of Git.
Small sample documents can be tracked in `samples/` under each raw format
directory. Record dependency and model versions to reproduce experiments.

## Requirements

- Cover all 10 cybersecurity attack categories and at least four document formats.
- Use hybrid dense and BM25 retrieval with re-ranking, citation enforcement, and
  prompt injection defense.
- Create 40 benchmark questions: 32 answerable and 8 unanswerable.
- Compare a base LLM with RAG using Context Precision, Context Recall,
  Faithfulness, Answer Correctness, and Trap Abstention Rate.
- Produce machine-readable results and an evaluation report of at most five pages.
- Ensure reproducible execution and preserve individual Git contributions.
