"""Dense semantic and BM25 retrieval using the saved document chunks."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.indexer import DEFAULT_INDEX_DIR, MODEL_NAME, load_index, load_index_config
from src.models import RetrievedChunk

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
TOKEN_PATTERN = re.compile(
    r"\bCVE-\d{4}-\d{4,}\b|[a-z0-9]+(?:[._/-][a-z0-9]+)*", re.IGNORECASE
)


def tokenize(text: str) -> list[str]:
    """Lowercase text and retain technical identifiers as single tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    k: int = 60,
) -> list[RetrievedChunk]:
    """Combine two ranked lists by chunk ID using reciprocal rank scores."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")

    chunks: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}
    for ranking in (dense_results, bm25_results):
        seen_chunk_ids: set[str] = set()
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result.chunk.chunk_id
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            chunks.setdefault(chunk_id, result)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)

    return [
        RetrievedChunk(chunk=chunks[chunk_id].chunk, score=scores[chunk_id])
        for chunk_id in sorted(scores, key=lambda item: (-scores[item], item))
    ]


class DenseRetriever:
    """Load the index, embedding model, and BM25 corpus once for repeated queries."""

    def __init__(
        self,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
        device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        self.index, self.chunks = load_index(index_dir)
        self._bm25_tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.bm25 = BM25Okapi(self._bm25_tokens)
        self.model_name = load_index_config(index_dir)["model_name"]
        self.device = device
        self._cross_encoder: Any | None = None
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

    def retrieve_bm25(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return matching chunks ranked by BM25 score, with stable tie ordering."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        query_tokens = tokenize(query.strip())
        if not query_tokens:
            return []

        query_terms = set(query_tokens)
        scores = self.bm25.get_scores(query_tokens)
        ranked = sorted(
            (
                (position, float(score))
                for position, score in enumerate(scores)
                if query_terms.intersection(self._bm25_tokens[position])
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            RetrievedChunk(chunk=self.chunks[position], score=score)
            for position, score in ranked[:top_k]
        ]

    def retrieve_hybrid(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Fuse the top dense and BM25 candidate lists with reciprocal rank fusion."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        dense_results = self.retrieve(query, top_k=20)
        bm25_results = self.retrieve_bm25(query, top_k=20)
        return reciprocal_rank_fusion(dense_results, bm25_results)[:top_k]

    def retrieve_reranked(
        self, query: str, top_k: int = 5
    ) -> list[RetrievedChunk]:
        """Re-rank the top 20 hybrid candidates with a cross-encoder."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        candidates = self.retrieve_hybrid(query, top_k=20)
        if not candidates:
            return []

        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(
                CROSS_ENCODER_MODEL_NAME, device=self.device
            )
            if self.device == "cpu":
                # Avoid this runtime's NaN logits from the checkpoint's unaligned fp32 weights.
                self._cross_encoder.model.double()

        pairs = [(query, result.chunk.text) for result in candidates]
        scores = self._cross_encoder.predict(pairs)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        return [
            RetrievedChunk(chunk=result.chunk, score=float(score))
            for result, score in ranked[:top_k]
        ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Search the AttackRAG index with dense, BM25, hybrid, "
            "or cross-encoder re-ranking."
        )
    )
    parser.add_argument("query", help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--method",
        choices=("dense", "bm25", "hybrid", "reranked"),
        default="dense",
        help="Retrieval method (default: dense)",
    )
    args = parser.parse_args()

    retriever = DenseRetriever(args.index_dir, device=args.device)
    retrieve_methods = {
        "dense": retriever.retrieve,
        "bm25": retriever.retrieve_bm25,
        "hybrid": retriever.retrieve_hybrid,
        "reranked": retriever.retrieve_reranked,
    }
    retrieve = retrieve_methods[args.method]
    score_labels = {
        "dense": "Score",
        "bm25": "BM25 score",
        "hybrid": "RRF score",
        "reranked": "Cross-encoder score",
    }
    for result in retrieve(args.query, top_k=args.top_k):
        print(
            f"{score_labels[args.method]}: {result.score:.4f} "
            f"| Chunk: {result.chunk.chunk_id}"
        )
        print(f"Metadata: {json.dumps(result.chunk.metadata, ensure_ascii=False)}")
        print(f"Preview: {' '.join(result.chunk.text.split())[:300]}\n")


if __name__ == "__main__":
    main()
