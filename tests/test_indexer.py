"""Tests for chunk validation, embedding, and FAISS persistence."""

import json
import sys
from dataclasses import asdict

import faiss
import numpy as np
import pytest

from src import indexer
from src.indexer import (
    CONFIG_FILENAME,
    INDEX_FILENAME,
    MAPPING_FILENAME,
    build_index,
    load_chunks,
    load_index,
    load_index_config,
    save_index,
)
from src.models import DocumentChunk


class FakeModel:
    max_seq_length = 2

    @staticmethod
    def tokenizer(text: str, **_kwargs: object) -> dict[str, list[str]]:
        return {"input_ids": text.split()}

    @staticmethod
    def encode(texts: list[str], **kwargs: object) -> np.ndarray:
        assert kwargs["normalize_embeddings"] is True
        return np.array(
            [[3.0, 9.0, 0.0, 9.0], [0.0, 9.0, 2.0, 9.0]], dtype=np.float64
        )[: len(texts), ::2]


def _chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk("chunk-1", "one two three", {"page": 1}),
        DocumentChunk("chunk-2", "four", {"page": 2}),
    ]


def test_load_chunks_validates_records_and_rejects_duplicate_ids(tmp_path) -> None:
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(
        json.dumps(
            [
                {"chunk_id": "same", "text": "first", "metadata": {}},
                {"chunk_id": "same", "text": "second", "metadata": {}},
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        load_chunks(chunks_path)


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        ([], "At least one chunk"),
        ([DocumentChunk("chunk-1", "  ", {})], "empty text"),
        ([DocumentChunk("", "text", {})], "Chunk ID"),
    ],
)
def test_build_rejects_invalid_chunks(
    chunks: list[DocumentChunk], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_index(chunks, model=FakeModel())


def test_build_index_normalizes_embeddings_and_warns_for_long_chunk(caplog) -> None:
    chunks = _chunks()
    index = build_index(chunks, model=FakeModel())

    assert index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert index.ntotal == 2
    assert [np.linalg.norm(index.reconstruct(i)) for i in range(2)] == pytest.approx(
        [1.0, 1.0]
    )
    scores, rows = index.search(np.array([[1.0, 0.0]], dtype=np.float32), 2)
    assert rows[0].tolist() == [0, 1]
    assert scores[0].tolist() == pytest.approx([1.0, 0.0])
    assert "chunk-1" in caplog.text
    assert "exceeding model limit 2" in caplog.text


def test_save_and_load_index_preserves_row_mapping(tmp_path) -> None:
    chunks = _chunks()
    index = build_index(chunks, model=FakeModel())

    index_path, mapping_path = save_index(
        index, chunks, tmp_path / "indexes", model_name="test/model"
    )
    loaded_index, loaded_chunks = load_index(tmp_path / "indexes")
    config = load_index_config(tmp_path / "indexes")

    assert index_path.is_file()
    assert mapping_path.is_file()
    assert loaded_index.ntotal == len(loaded_chunks) == 2
    assert [chunk.chunk_id for chunk in loaded_chunks] == ["chunk-1", "chunk-2"]
    assert loaded_chunks[0].metadata == {"page": 1}
    assert loaded_index.reconstruct(0) == pytest.approx([1.0, 0.0])
    assert loaded_index.reconstruct(1) == pytest.approx([0.0, 1.0])
    assert config == {
        "model_name": "test/model",
        "embedding_dimension": 2,
        "index_type": "IndexHNSWFlat",
        "similarity_metric": "inner_product",
        "chunk_count": 2,
    }


def test_load_rejects_mapping_with_wrong_count(tmp_path) -> None:
    chunks = _chunks()
    save_index(build_index(chunks, model=FakeModel()), chunks, tmp_path, "test/model")
    mapping_path = tmp_path / MAPPING_FILENAME
    records = json.loads(mapping_path.read_text(encoding="utf-8"))
    mapping_path.write_text(json.dumps(records[:1]), encoding="utf-8")

    with pytest.raises(ValueError, match="Chunk count"):
        load_index(tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("embedding_dimension", 3, "dimensions"),
        ("chunk_count", 3, "Chunk count"),
        ("index_type", "IndexFlatIP", "Index type"),
        ("similarity_metric", "l2", "similarity metric"),
    ],
)
def test_load_rejects_invalid_or_inconsistent_configuration(
    tmp_path, field: str, value: object, message: str
) -> None:
    chunks = _chunks()
    save_index(build_index(chunks, model=FakeModel()), chunks, tmp_path, "test/model")
    config_path = tmp_path / CONFIG_FILENAME
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config[field] = value
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_index(tmp_path)


def test_load_rejects_index_with_wrong_metric(tmp_path) -> None:
    chunks = _chunks()
    save_index(build_index(chunks, model=FakeModel()), chunks, tmp_path, "test/model")
    wrong_index = faiss.IndexHNSWFlat(2, 32, faiss.METRIC_L2)
    wrong_index.add(np.eye(2, dtype=np.float32))
    faiss.write_index(wrong_index, str(tmp_path / INDEX_FILENAME))

    with pytest.raises(ValueError, match="similarity metric"):
        load_index(tmp_path)


def test_load_rejects_wrong_index_type(tmp_path) -> None:
    chunks = _chunks()
    save_index(build_index(chunks, model=FakeModel()), chunks, tmp_path, "test/model")
    wrong_index = faiss.IndexFlatIP(2)
    wrong_index.add(np.eye(2, dtype=np.float32))
    faiss.write_index(wrong_index, str(tmp_path / INDEX_FILENAME))

    with pytest.raises(ValueError, match="Index type"):
        load_index(tmp_path)


def test_load_requires_configuration_for_old_indexes(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path)


def test_cli_saves_the_selected_model_name(tmp_path, monkeypatch) -> None:
    chunks_path = tmp_path / "input.json"
    chunks_path.write_text(
        json.dumps([asdict(chunk) for chunk in _chunks()]), encoding="utf-8"
    )
    index_dir = tmp_path / "indexes"
    loaded_models = []

    def fake_load_model(name: str, device: str) -> FakeModel:
        loaded_models.append((name, device))
        return FakeModel()

    monkeypatch.setattr(indexer, "_load_model", fake_load_model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "indexer",
            "--chunks",
            str(chunks_path),
            "--index-dir",
            str(index_dir),
            "--model",
            "test/selected",
        ],
    )
    indexer.main()

    assert loaded_models == [("test/selected", "cpu")]
    assert load_index_config(index_dir)["model_name"] == "test/selected"
    assert len(load_index(index_dir)[1]) == 2


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([[0, 0], [0, 1]], dtype=np.float32),
        np.array([[np.nan, 0], [0, 1]], dtype=np.float32),
        np.array([[1, 0]], dtype=np.float32),
        np.empty((2, 0), dtype=np.float32),
    ],
)
def test_build_rejects_invalid_embeddings(embeddings: np.ndarray) -> None:
    class InvalidModel(FakeModel):
        @staticmethod
        def encode(texts: list[str], **kwargs: object) -> np.ndarray:
            return embeddings

    with pytest.raises(ValueError):
        build_index(_chunks(), model=InvalidModel())


def test_save_requires_model_name(tmp_path) -> None:
    chunks = _chunks()
    with pytest.raises(ValueError, match="model_name"):
        save_index(build_index(chunks, model=FakeModel()), chunks, tmp_path)
