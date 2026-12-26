"""Focused tests for dense retrieval without downloading a model."""

import sys
from types import SimpleNamespace

import faiss
import numpy as np
import pytest

from src import retriever
from src.indexer import MODEL_NAME, save_index
from src.models import DocumentChunk, RetrievedChunk
from src.retriever import (
    QUERY_INSTRUCTION,
    DenseRetriever,
    reciprocal_rank_fusion,
    tokenize,
)


def retrieved(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(DocumentChunk(chunk_id, chunk_id, {}), score=0.0)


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


def test_rrf_combines_ranks_deduplicates_and_breaks_ties_by_chunk_id() -> None:
    dense = [retrieved("b"), retrieved("a")]
    bm25 = [retrieved("b"), retrieved("c")]

    results = reciprocal_rank_fusion(dense, bm25)

    assert [item.chunk.chunk_id for item in results] == ["b", "a", "c"]
    assert [item.score for item in results] == pytest.approx(
        [1 / 61 + 1 / 61, 1 / 62, 1 / 62]
    )
    assert results[0].chunk is dense[0].chunk


def test_rrf_handles_empty_rankings() -> None:
    assert reciprocal_rank_fusion([], []) == []
    assert [item.chunk.chunk_id for item in reciprocal_rank_fusion([retrieved("x")], [])] == [
        "x"
    ]


def test_hybrid_retrieval_requests_20_candidates_and_limits_results(
    index_dir, monkeypatch
) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    calls = []

    def dense(query: str, top_k: int) -> list[RetrievedChunk]:
        calls.append(("dense", query, top_k))
        return [retrieved("shared"), retrieved("dense")]

    def bm25(query: str, top_k: int) -> list[RetrievedChunk]:
        calls.append(("bm25", query, top_k))
        return [retrieved("shared"), retrieved("keyword")]

    monkeypatch.setattr(search, "retrieve", dense)
    monkeypatch.setattr(search, "retrieve_bm25", bm25)

    results = search.retrieve_hybrid("question", top_k=2)

    assert calls == [("dense", "question", 20), ("bm25", "question", 20)]
    assert [item.chunk.chunk_id for item in results] == ["shared", "dense"]
    assert results[0].score == pytest.approx(1 / 61 + 1 / 61)


def test_reranked_retrieval_sorts_scores_and_preserves_chunks(
    index_dir, monkeypatch
) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    candidates = [
        RetrievedChunk(DocumentChunk("first", "First text", {"page": 1}), 0.1),
        RetrievedChunk(DocumentChunk("second", "Second text", {"page": 2}), 0.2),
    ]
    calls = []
    hybrid_calls = []

    class FakeCrossEncoder:
        def __init__(self, model_name: str, device: str) -> None:
            calls.append(("load", model_name, device))
            self.model = SimpleNamespace(double=lambda: calls.append(("double",)))

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            calls.append(("predict", pairs))
            return [0.25, 0.9]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=FakeCrossEncoder),
    )

    def hybrid(query: str, top_k: int) -> list[RetrievedChunk]:
        hybrid_calls.append((query, top_k))
        return candidates

    monkeypatch.setattr(search, "retrieve_hybrid", hybrid)

    results = search.retrieve_reranked("original question", top_k=1)

    assert calls == [
        ("load", retriever.CROSS_ENCODER_MODEL_NAME, "cpu"),
        ("double",),
        (
            "predict",
            [
                ("original question", "First text"),
                ("original question", "Second text"),
            ],
        ),
    ]
    assert hybrid_calls == [("original question", 20)]
    assert [item.chunk.chunk_id for item in results] == ["second"]
    assert results[0].score == 0.9
    assert results[0].chunk is candidates[1].chunk
    assert results[0].chunk.metadata == {"page": 2}


def test_reranker_loads_lazily_and_only_once(index_dir, monkeypatch) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    candidates = [retrieved("candidate")]
    calls = []

    class FakeCrossEncoder:
        def __init__(self, model_name: str, device: str) -> None:
            calls.append((model_name, device))
            self.model = SimpleNamespace(double=lambda: calls.append(("double",)))

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [1.0]

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=FakeCrossEncoder),
    )
    monkeypatch.setattr(search, "retrieve_hybrid", lambda query, top_k: candidates)

    assert search.retrieve_bm25("first")
    assert calls == []
    search.retrieve_reranked("first")
    search.retrieve_reranked("second")

    assert calls == [(retriever.CROSS_ENCODER_MODEL_NAME, "cpu"), ("double",)]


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


def test_cli_can_select_hybrid(index_dir, monkeypatch, capsys) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    monkeypatch.setattr(retriever, "DenseRetriever", lambda *args, **kwargs: search)
    monkeypatch.setattr(
        sys, "argv", ["retriever", "first", "--method", "hybrid", "--top-k", "1"]
    )

    retriever.main()

    output = capsys.readouterr().out
    assert "RRF score:" in output
    assert "Chunk: first" in output


def test_cli_can_select_reranked(index_dir, monkeypatch, capsys) -> None:
    search = DenseRetriever(index_dir, model=FakeModel())
    monkeypatch.setattr(retriever, "DenseRetriever", lambda *args, **kwargs: search)
    monkeypatch.setattr(
        search, "retrieve_reranked", lambda query, top_k: [retrieved("first")]
    )
    monkeypatch.setattr(
        sys, "argv", ["retriever", "first", "--method", "reranked", "--top-k", "1"]
    )

    retriever.main()

    output = capsys.readouterr().out
    assert "Cross-encoder score:" in output
    assert "Chunk: first" in output
