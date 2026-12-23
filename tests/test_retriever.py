"""Focused tests for dense retrieval without downloading a model."""

import sys
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from src import retriever
from src.indexer import MODEL_NAME, save_index
from src.models import DocumentChunk, RetrievedChunk
from src.retriever import QUERY_INSTRUCTION, DenseRetriever, tokenize


class FakeModel:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.queries.extend(texts)
        assert kwargs["normalize_embeddings"] is True
        # A non-contiguous float64 array also checks conversion for FAISS.
        return np.array([[3.0, 9.0, 0.0, 9.0]], dtype=np.float64)[:, ::2]


@pytest.fixture
def index_dir(tmp_path):
    chunks = [
        DocumentChunk("first", "First document", {"page": 1}),
        DocumentChunk("second", "Second document", {"page": 2}),
    ]
    index = faiss.IndexHNSWFlat(2, 32, faiss.METRIC_INNER_PRODUCT)
    index.add(np.eye(2, dtype=np.float32))
    save_index(index, chunks, tmp_path, model_name=MODEL_NAME)
    return tmp_path


def test_retrieval_returns_ranked_chunks_and_normalized_scores(index_dir) -> None:
    model = FakeModel()
    search = DenseRetriever(index_dir, model=model)

    results = search.retrieve("  factual question  ")

    assert model.queries == [QUERY_INSTRUCTION + "factual question"]
    assert [item.chunk.chunk_id for item in results] == ["first", "second"]
    assert all(isinstance(item, RetrievedChunk) for item in results)
    assert [item.score for item in results] == pytest.approx([1.0, 0.0])
    assert results[0].chunk.metadata == {"page": 1}


def test_tokenize_lowercases_and_preserves_technical_identifiers() -> None:
    assert tokenize("CVE-2024-12345 and C2-Server") == [
        "cve-2024-12345",
        "and",
        "c2-server",
    ]


def test_bm25_returns_matching_chunks_and_breaks_ties_by_chunk_order(index_dir) -> None:
    model = FakeModel()
    search = DenseRetriever(index_dir, model=model)

    results = search.retrieve_bm25("DOCUMENT", top_k=2)

    assert [item.chunk.chunk_id for item in results] == ["first", "second"]
    assert all(isinstance(item, RetrievedChunk) for item in results)
    assert model.queries == []


def test_bm25_returns_no_chunks_when_query_terms_do_not_match(index_dir) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())

    assert search.retrieve_bm25("unrelated-term") == []


def test_instruction_is_applied_only_once(index_dir) -> None:
    model = FakeModel()
    search = DenseRetriever(index_dir, model=model)
    question = QUERY_INSTRUCTION + "question"

    search.retrieve(question)
    search.retrieve(QUERY_INSTRUCTION)

    assert model.queries == [question, QUERY_INSTRUCTION.rstrip()]


def test_other_models_do_not_receive_bge_instruction(index_dir) -> None:
    chunks = [DocumentChunk("first", "text", {})]
    index = faiss.IndexHNSWFlat(2, 32, faiss.METRIC_INNER_PRODUCT)
    index.add(np.array([[1.0, 0.0]], dtype=np.float32))
    save_index(index, chunks, index_dir, model_name="other/model")
    model = FakeModel()

    DenseRetriever(index_dir, model=model).retrieve("question")

    assert model.queries == ["question"]


def test_model_loads_once_with_configured_name_and_cpu(index_dir, monkeypatch) -> None:
    calls = []
    model = FakeModel()

    def load_model(name: str, device: str) -> FakeModel:
        calls.append((name, device))
        return model

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=load_model)
    )
    search = DenseRetriever(index_dir)
    search.retrieve("first question", top_k=1)
    search.retrieve("second question", top_k=1)

    assert calls == [(MODEL_NAME, "cpu")]
    assert len(model.queries) == 2


@pytest.mark.parametrize("query", ["", "  ", None])
def test_rejects_empty_queries(index_dir, query) -> None:
    with pytest.raises(ValueError, match="Query"):
        DenseRetriever(index_dir, model=FakeModel()).retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_rejects_invalid_top_k(index_dir, top_k) -> None:
    with pytest.raises(ValueError, match="top_k"):
        DenseRetriever(index_dir, model=FakeModel()).retrieve("question", top_k)


@pytest.mark.parametrize(
    "embedding",
    [
        np.array([[1.0, 2.0, 3.0]]),
        np.array([[np.nan, 0.0]]),
        np.array([[0.0, 0.0]]),
    ],
)
def test_rejects_invalid_query_embeddings(index_dir, embedding) -> None:
    model = FakeModel()
    model.encode = lambda texts, **kwargs: embedding
    with pytest.raises(ValueError, match="embedding"):
        DenseRetriever(index_dir, model=model).retrieve("question")


def test_ignores_invalid_faiss_positions(index_dir) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())

    class FakeIndex:
        d = 2
        ntotal = 3

        @staticmethod
        def search(embedding: np.ndarray, top_k: int):
            assert embedding.dtype == np.float32
            assert embedding.flags.c_contiguous
            assert np.linalg.norm(embedding) == pytest.approx(1.0)
            return np.array([[1.0, 0.7, 0.5]]), np.array([[0, -1, 2]])

    search.index = FakeIndex()
    results = search.retrieve("question", top_k=3)
    assert [result.chunk.chunk_id for result in results] == ["first"]


def test_cli_displays_scores_metadata_and_preview(index_dir, monkeypatch, capsys) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    monkeypatch.setattr(retriever, "DenseRetriever", lambda *args, **kwargs: search)
    monkeypatch.setattr(sys, "argv", ["retriever", "question", "--top-k", "1"])

    retriever.main()

    output = capsys.readouterr().out
    assert "Score: 1.0000" in output
    assert "Chunk: first" in output
    assert '"page": 1' in output
    assert "First document" in output


def test_cli_can_select_bm25(index_dir, monkeypatch, capsys) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    monkeypatch.setattr(retriever, "DenseRetriever", lambda *args, **kwargs: search)
    monkeypatch.setattr(
        sys, "argv", ["retriever", "first", "--method", "bm25", "--top-k", "1"]
    )

    retriever.main()

    output = capsys.readouterr().out
    assert "BM25 score:" in output
    assert "Chunk: first" in output
