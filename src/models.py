"""Provider-independent data contracts shared by AttackRAG components."""

from dataclasses import dataclass


@dataclass
class DocumentChunk:
    """A uniquely identified piece of a source document and its metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, object]


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with its retrieval or re-ranking score."""

    chunk: DocumentChunk
    score: float


@dataclass
class BenchmarkQuestion:
    """A question, its optional reference answer, and expected evidence."""

    question_id: str
    question: str
    ground_truth: str | None
    is_trap: bool
    expected_chunk_ids: list[str]


@dataclass
class RAGResponse:
    """An answer, evidence identifiers, citations, and abstention status."""

    answer: str
    retrieved_chunk_ids: list[str]
    citations: list[str]
    abstained: bool
