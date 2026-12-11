"""Exact local cosine recall and a Milvus server adapter with scalar prefilters."""

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from projects.tutor_agent.knowledge.models import (
    KnowledgeChunk,
    RetrievalFilter,
    RetrievedCandidate,
    cefr_to_rank,
)

from .embedders import normalize


class VectorStore(Protocol):
    def add(self, chunks: list[KnowledgeChunk], vectors: np.ndarray) -> None: ...
    def search(
        self, query_vector: np.ndarray, top_k: int = 15, filters: RetrievalFilter | None = None
    ) -> list[RetrievedCandidate]: ...


def validate_vectors(chunks: list[KnowledgeChunk], vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(chunks) != vectors.shape[0] or vectors.shape[1] == 0:
        raise ValueError("Expected one nonempty vector per chunk")
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk_id in batch")
    return normalize(vectors)


class LocalNumpyVectorStore:
    """storage_dir is the storage root; files live in its milvus subdirectory."""

    def __init__(self, storage_dir: str | Path):
        self.directory = Path(storage_dir) / "milvus"
        self.chunks: list[KnowledgeChunk] = []
        self.vectors = np.empty((0, 0), dtype=np.float32)

    def add(self, chunks: list[KnowledgeChunk], vectors: np.ndarray) -> None:
        vectors = validate_vectors(chunks, vectors)
        if self.chunks and vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError("Vector dimensions must match existing index")
        # Idempotent upsert, preserving stable order and preventing duplicate recall.
        positions = {chunk.chunk_id: i for i, chunk in enumerate(self.chunks)}
        rows = list(self.vectors)
        for chunk, vector in zip(chunks, vectors, strict=True):
            if chunk.chunk_id in positions:
                index = positions[chunk.chunk_id]
                self.chunks[index], rows[index] = chunk, vector
            else:
                positions[chunk.chunk_id] = len(self.chunks)
                self.chunks.append(chunk)
                rows.append(vector)
        self.vectors = np.asarray(rows, dtype=np.float32).reshape(-1, vectors.shape[1])

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.directory / "vectors.npz", vectors=self.vectors)
        (self.directory / "chunks.jsonl").write_text(
            "".join(c.model_dump_json() + "\n" for c in self.chunks), encoding="utf-8"
        )

    def load(self) -> "LocalNumpyVectorStore":
        chunks = [
            KnowledgeChunk.model_validate_json(line)
            for line in (self.directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        with np.load(self.directory / "vectors.npz", allow_pickle=False) as data:
            vectors = data["vectors"]
        if not chunks and vectors.shape == (0, 0):
            self.chunks, self.vectors = [], vectors.astype(np.float32)
        else:
            validate_vectors(chunks, vectors)
            norms = np.linalg.norm(vectors, axis=1)
            if not np.all(np.isclose(norms, 1, atol=1e-5) | (norms == 0)):
                raise ValueError("Persisted vectors must be normalized")
            self.vectors = vectors.astype(np.float32)
            self.chunks = chunks
        return self

    def search(
        self, query_vector: np.ndarray, top_k: int = 15, filters: RetrievalFilter | None = None
    ) -> list[RetrievedCandidate]:
        if top_k <= 0 or not self.chunks:
            return []
        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.shape != (self.vectors.shape[1],):
            raise ValueError("Query dimension differs from index")
        vector = normalize(vector)
        eligible = [i for i, c in enumerate(self.chunks) if filters is None or filters.matches(c)]
        scores = self.vectors[eligible] @ vector
        order = sorted(range(len(eligible)), key=lambda i: (-float(scores[i]), eligible[i]))[:top_k]
        return [
            RetrievedCandidate(
                chunk=self.chunks[eligible[i]], dense_rank=rank, dense_score=float(scores[i])
            )
            for rank, i in enumerate(order, 1)
        ]


def build_milvus_filter_expr(filters: RetrievalFilter | None) -> str:
    if filters is None:
        return ""
    if filters.source_types == [] or filters.grammar_tags == []:
        return "cefr_rank < 0"
    clauses = []
    if filters.max_cefr_level is not None:
        clauses.append(f"cefr_rank <= {cefr_to_rank(filters.max_cefr_level)}")
    if filters.source_types is not None:
        clauses.append("source_type in " + json.dumps([s.value for s in filters.source_types]))
    if filters.grammar_tags is not None:
        # grammar_tags is a JSON array in the quick-setup dynamic schema.
        clauses.append("json_contains_any(grammar_tags, " + json.dumps(filters.grammar_tags) + ")")
    return " and ".join(clauses)


class MilvusVectorStore:
    def __init__(
        self,
        uri: str = "http://localhost:19530",
        collection_name: str = "alix_knowledge",
        *,
        client=None,
    ):
        if client is None:
            from pymilvus import MilvusClient

            client = MilvusClient(uri=uri)
        self.client, self.collection_name = client, collection_name

    def add(self, chunks: list[KnowledgeChunk], vectors: np.ndarray) -> None:
        vectors = validate_vectors(chunks, vectors)
        if not chunks:
            return
        if not self.client.has_collection(collection_name=self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                dimension=vectors.shape[1],
                primary_field_name="chunk_id",
                id_type="string",
                max_length=64,
                vector_field_name="vector",
                metric_type="IP",
                auto_id=False,
                enable_dynamic_field=True,
            )
        rows = [
            {**c.model_dump(mode="json"), "vector": v.tolist()}
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for start in range(0, len(rows), 100):
            self.client.upsert(collection_name=self.collection_name, data=rows[start : start + 100])

    def search(
        self, query_vector: np.ndarray, top_k: int = 15, filters: RetrievalFilter | None = None
    ) -> list[RetrievedCandidate]:
        if top_k <= 0:
            return []
        result = self.client.search(
            collection_name=self.collection_name,
            data=[normalize(query_vector).tolist()],
            anns_field="vector",
            limit=top_k,
            filter=build_milvus_filter_expr(filters),
            output_fields=list(KnowledgeChunk.model_fields),
            search_params={"metric_type": "IP", "params": {}},
        )
        candidates = []
        for hit in result[0]:
            chunk = KnowledgeChunk.model_validate(hit["entity"])
            if filters is None or filters.matches(chunk):
                candidates.append(
                    RetrievedCandidate(
                        chunk=chunk,
                        dense_rank=len(candidates) + 1,
                        dense_score=float(hit["distance"]),
                    )
                )
        return candidates

    def close(self):
        self.client.close()
