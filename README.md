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

## Building the dense index

After ingestion has generated `data/processed/chunks.json`, run:

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m src.indexer
```
The indexer uses BGE-small-en-v1.5 to generate normalized embeddings
and stores them in a FAISS HNSW index using cosine similarity.

Generated files in `data/indexes/`:
- `chunks.faiss` — vector index
- `chunks.json` — original chunk mapping
- `index_config.json` — embedding model and index configuration

The embedding model is downloaded automatically on the first run.
CPU is used by default.

Run indexing tests with:

```sh
python -m pytest tests/test_indexer.py
```

Rebuild the index whenever the document chunks or embedding model change.
The indexer warns when chunks exceed the model's token limit.
## Dense retrieval

After building the index, run:

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m src.retriever "What are the main cyber threats?" --top-k 5
```

The retriever uses BGE and cosine similarity to find relevant document
chunks in the FAISS index.

Python usage:

```python
from src.retriever import DenseRetriever

retriever = DenseRetriever()
results = retriever.retrieve("What are the main cyber threats?", top_k=5)
```

Select BM25 keyword retrieval from the CLI with `--method bm25` (dense remains
the default):

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m src.retriever "What are the main cyber threats?" --method bm25 --top-k 5
```

Or call BM25 directly from Python:

```python
results = retriever.retrieve_bm25("What are the main cyber threats?", top_k=5)
```

BM25 scores are keyword-relevance scores, not cosine similarities or
probabilities. BM25 returns no chunks when none of the query terms match.

Use hybrid retrieval to combine dense and BM25 rankings with RRF:

```sh
python -m src.retriever "What are the main cyber threats?" --method hybrid --top-k 5
```

RRF scores are rank-fusion scores, not cosine similarities or probabilities.

Re-rank up to 20 hybrid candidates with the cross-encoder (loaded only when
requested and using CPU by default):

```sh
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -m src.retriever "What are the main cyber threats?" --method reranked --top-k 5
```

```python
results = retriever.retrieve_reranked("What are the main cyber threats?", top_k=5)
```

The cross-encoder score is a relevance score, not a calibrated probability;
there is no score threshold for abstention. CPU inference uses float64 in this
project's current environment to avoid non-finite logits from its float32
checkpoint tensors, which trades some inference speed for reliable scores.

Run tests:

```sh
python -m pytest tests/test_retriever.py
```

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
