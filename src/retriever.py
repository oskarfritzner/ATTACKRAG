"""Dense semantic retrieval using the saved FAISS index."""

import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.indexer import DEFAULT_INDEX_DIR, MODEL_NAME, load_index, load_index_config
from src.models import RetrievedChunk

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    """Load the index and embedding model once for repeated queries."""

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        self.index, self.chunks = load_index(index_dir)
        self.model_name = load_index_config(index_dir)["model_name"]
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name, device=device)
        self.model = model

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the highest-scoring chunks for a non-empty query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        query = query.strip()
        if (
            self.model_name.lower() == MODEL_NAME.lower()
            and query != QUERY_INSTRUCTION.rstrip()
            and not query.startswith(QUERY_INSTRUCTION)
        ):
            query = QUERY_INSTRUCTION + query

        embedding = np.ascontiguousarray(
            self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if embedding.shape != (1, self.index.d):
            raise ValueError(f"Query embedding must have dimension {self.index.d}.")
        if not np.isfinite(embedding).all() or np.linalg.norm(embedding) == 0:
            raise ValueError("Query embedding must be finite and non-zero.")
        faiss.normalize_L2(embedding)

        scores, positions = self.index.search(
            embedding, min(top_k, self.index.ntotal)
        )
        return [
            RetrievedChunk(chunk=self.chunks[position], score=float(score))
            for score, position in zip(scores[0], positions[0])
            if 0 <= position < len(self.chunks)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the dense AttackRAG index.")
    parser.add_argument("query", help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    retriever = DenseRetriever(args.index_dir, device=args.device)
    for result in retriever.retrieve(args.query, top_k=args.top_k):
        print(f"Score: {result.score:.4f} | Chunk: {result.chunk.chunk_id}")
        print(f"Metadata: {json.dumps(result.chunk.metadata, ensure_ascii=False)}")
        print(f"Preview: {' '.join(result.chunk.text.split())[:300]}\n")


if __name__ == "__main__":
    main()
