"""Member 2: Embedding generation and FAISS HNSW indexing for document chunks."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from src.models import DocumentChunk

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")
DEFAULT_INDEX_DIR = Path("data/indexes")
INDEX_FILENAME = "chunks.faiss"
MAPPING_FILENAME = "chunks.json"
CONFIG_FILENAME = "index_config.json"
HNSW_M = 32


def validate_chunks(chunks: Sequence[DocumentChunk]) -> None:
    """Reject empty chunks and IDs that would make the mapping ambiguous."""
    if not chunks:
        raise ValueError("At least one chunk is required to build an index.")

    seen_ids: set[str] = set()
    for chunk in chunks:
        if not chunk.chunk_id.strip():
            raise ValueError("Chunk ID must not be empty.")
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)
        if not chunk.text.strip():
            raise ValueError(f"Chunk {chunk.chunk_id} has empty text.")


def load_chunks(path: str | Path = DEFAULT_CHUNKS_PATH) -> list[DocumentChunk]:
    """Load and validate chunks serialized by ``src.ingest``."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    chunks = [
        DocumentChunk(record["chunk_id"], record["text"], record["metadata"])
        for record in records
    ]
    validate_chunks(chunks)
    return chunks


def _load_model(model_name: str, device: str) -> Any:
    """Import Sentence Transformers only when indexing is requested."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


def build_index(
    chunks: Sequence[DocumentChunk],
    model: Any | None = None,
    model_name: str = MODEL_NAME,
    device: str = "cpu",
) -> faiss.Index:
    """Encode chunks and build an inner-product HNSW index over unit vectors."""
    validate_chunks(chunks)
    encoder = model if model is not None else _load_model(model_name, device)
    for chunk in chunks:
        tokens = encoder.tokenizer(
            chunk.text, add_special_tokens=True, truncation=False
        )["input_ids"]
        if len(tokens) > encoder.max_seq_length:
            LOGGER.warning(
                "Chunk %s has %d tokens, exceeding model limit %d; "
                "the encoder will truncate it.",
                chunk.chunk_id,
                len(tokens),
                encoder.max_seq_length,
            )

    embeddings = np.ascontiguousarray(
        encoder.encode(
            [chunk.text for chunk in chunks],
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("The encoder must return one 2D embedding per chunk.")
    if embeddings.shape[1] == 0 or not np.isfinite(embeddings).all():
        raise ValueError("Embeddings must have a non-zero dimension and finite values.")
    if np.any(np.linalg.norm(embeddings, axis=1) == 0):
        raise ValueError("The encoder returned a zero-length embedding.")

    # Enforce unit length even when a compatible injected encoder ignores the flag.
    faiss.normalize_L2(embeddings)
    index = faiss.IndexHNSWFlat(
        embeddings.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT
    )
    index.add(embeddings)
    return index


def save_index(
    index: faiss.Index,
    chunks: Sequence[DocumentChunk],
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    model_name: str | None = None,
) -> tuple[Path, Path]:
    """Persist the index and mapping; model_name must match the encoder used."""
    validate_chunks(chunks)
    if not model_name or not model_name.strip():
        raise ValueError("Provide the model_name used to build the index.")
    if not isinstance(index, faiss.IndexHNSWFlat):
        raise ValueError("Index must be a FAISS IndexHNSWFlat.")
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Index must use inner product similarity.")
    if index.ntotal != len(chunks):
        raise ValueError("Index size must match the number of mapped chunks.")

    output_dir = Path(index_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / INDEX_FILENAME
    mapping_path = output_dir / MAPPING_FILENAME
    config = {
        "model_name": model_name,
        "embedding_dimension": index.d,
        "index_type": "IndexHNSWFlat",
        "similarity_metric": "inner_product",
        "chunk_count": index.ntotal,
    }
    faiss.write_index(index, str(index_path))
    mapping_path.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], indent=2), encoding="utf-8"
    )
    (output_dir / CONFIG_FILENAME).write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    return index_path, mapping_path


def load_index_config(index_dir: str | Path = DEFAULT_INDEX_DIR) -> dict[str, Any]:
    """Read the configuration, including the model name for future retrieval."""
    return json.loads((Path(index_dir) / CONFIG_FILENAME).read_text(encoding="utf-8"))


def load_index(
    index_dir: str | Path = DEFAULT_INDEX_DIR,
) -> tuple[faiss.Index, list[DocumentChunk]]:
    """Load a persisted index and check compatibility with its mapping."""
    input_dir = Path(index_dir)
    config = load_index_config(input_dir)
    chunks = load_chunks(input_dir / MAPPING_FILENAME)
    index = faiss.read_index(str(input_dir / INDEX_FILENAME))
    if config["index_type"] != "IndexHNSWFlat" or not isinstance(
        index, faiss.IndexHNSWFlat
    ):
        raise ValueError("Index type does not match configuration: expected IndexHNSWFlat.")
    if (
        config["similarity_metric"] != "inner_product"
        or index.metric_type != faiss.METRIC_INNER_PRODUCT
    ):
        raise ValueError("Index similarity metric does not match configuration.")
    if index.d != config["embedding_dimension"]:
        raise ValueError("Index dimensions do not match configuration.")
    if index.ntotal != config["chunk_count"] or len(chunks) != config["chunk_count"]:
        raise ValueError(
            f"Chunk count mismatch: index has {index.ntotal} vectors, mapping has "
            f"{len(chunks)} chunks, configuration specifies {config['chunk_count']}."
        )
    return index, chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the AttackRAG dense index.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    chunks = load_chunks(args.chunks)
    index = build_index(chunks, model_name=args.model, device=args.device)
    index_path, mapping_path = save_index(
        index, chunks, args.index_dir, model_name=args.model
    )
    LOGGER.info(
        "Indexed %d chunks; saved index to %s, mapping to %s, and configuration to %s.",
        len(chunks),
        index_path,
        mapping_path,
        args.index_dir / CONFIG_FILENAME,
    )


if __name__ == "__main__":
    main()
