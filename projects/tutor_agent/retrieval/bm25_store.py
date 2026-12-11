"""Persisted rank_bm25 recall and Elasticsearch bool-query server recall."""

import json
from pathlib import Path
from typing import Protocol

from rank_bm25 import BM25Okapi

from projects.tutor_agent.knowledge.models import (
    KnowledgeChunk,
    RetrievalFilter,
    RetrievedCandidate,
    cefr_to_rank,
)

from .tokenizer import bilingual_tokenize


class LexicalStore(Protocol):
    def add(self, chunks: list[KnowledgeChunk]) -> None: ...
    def search(
        self, query: str, top_k: int = 15, filters: RetrievalFilter | None = None
    ) -> list[RetrievedCandidate]: ...


class LocalBM25Store:
    def __init__(self, storage_dir: str | Path):
        self.path = Path(storage_dir) / "milvus/bm25_index.json"
        self.chunks: list[KnowledgeChunk] = []
        self.tokens: list[list[str]] = []
        self._index = None

    def _rebuild(self):
        # Empty-token chunks must not cause division by zero in rank_bm25.
        self._index = (
            BM25Okapi([tokens or ["__empty__"] for tokens in self.tokens]) if self.tokens else None
        )

    def add(self, chunks: list[KnowledgeChunk]) -> None:
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk_id in batch")
        merged = {c.chunk_id: c for c in self.chunks}
        merged.update({c.chunk_id: c for c in chunks})
        self.chunks = list(merged.values())
        self.tokens = [bilingual_tokenize(c.indexed_text) for c in self.chunks]
        self._rebuild()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "chunks": [c.model_dump(mode="json") for c in self.chunks],
                    "tokens": self.tokens,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def load(self) -> "LocalBM25Store":
        data = json.loads(self.path.read_text(encoding="utf-8"))
        chunks = [KnowledgeChunk.model_validate(c) for c in data["chunks"]]
        tokens = data["tokens"]
        if len(tokens) != len(chunks) or tokens != [
            bilingual_tokenize(c.indexed_text) for c in chunks
        ]:
            raise ValueError("BM25 token/chunk mismatch; re-ingest the corpus")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk_id in persisted BM25 index")
        self.chunks, self.tokens = chunks, tokens
        self._rebuild()
        return self

    def search(
        self, query: str, top_k: int = 15, filters: RetrievalFilter | None = None
    ) -> list[RetrievedCandidate]:
        tokens = bilingual_tokenize(query)
        if top_k <= 0 or self._index is None or not tokens:
            return []
        scores = self._index.get_scores(tokens)
        query_tokens = set(tokens)
        # BM25Okapi can assign nonpositive IDF in tiny/homogeneous corpora.
        # Keep ranked token matches even then, while excluding nonmatches.
        eligible = [
            i
            for i, c in enumerate(self.chunks)
            if (filters is None or filters.matches(c)) and query_tokens.intersection(self.tokens[i])
        ]
        eligible.sort(key=lambda i: (-float(scores[i]), i))
        return [
            RetrievedCandidate(chunk=self.chunks[i], bm25_rank=rank, bm25_score=float(scores[i]))
            for rank, i in enumerate(eligible[:top_k], 1)
        ]


def build_elasticsearch_query(query: str, filters: RetrievalFilter | None = None) -> dict:
    constraints = []
    if filters is not None:
        if filters.source_types is not None:
            constraints.append({"terms": {"source_type": [s.value for s in filters.source_types]}})
        if filters.max_cefr_level is not None:
            constraints.append(
                {"range": {"cefr_rank": {"lte": cefr_to_rank(filters.max_cefr_level)}}}
            )
        if filters.grammar_tags is not None:
            constraints.append({"terms": {"grammar_tags": filters.grammar_tags}})
    return {
        "bool": {
            "must": [{"multi_match": {"query": query, "fields": ["indexed_text", "title^2"]}}],
            "filter": constraints,
        }
    }


class ElasticsearchBM25Store:
    def __init__(
        self, url: str = "http://localhost:9200", index_name: str = "alix_knowledge", *, client=None
    ):
        if client is None:
            from elasticsearch import Elasticsearch

            client = Elasticsearch(url)
        self.client, self.index_name = client, index_name

    def add(self, chunks: list[KnowledgeChunk]) -> None:
        if not chunks:
            return
        if not self.client.indices.exists(index=self.index_name):
            # Explicit keyword mappings make terms filters exact; CJK uses the standard analyzer.
            self.client.indices.create(
                index=self.index_name,
                mappings={
                    "properties": {
                        "source_type": {"type": "keyword"},
                        "grammar_tags": {"type": "keyword"},
                        "cefr_rank": {"type": "integer"},
                        "chunk_id": {"type": "keyword"},
                        "indexed_text": {"type": "text", "similarity": "BM25"},
                        "title": {"type": "text", "similarity": "BM25"},
                    }
                },
            )
        for start in range(0, len(chunks), 100):
            operations = []
            for chunk in chunks[start : start + 100]:
                operations.extend(
                    [
                        {"index": {"_index": self.index_name, "_id": chunk.chunk_id}},
                        chunk.model_dump(mode="json"),
                    ]
                )
            result = self.client.bulk(operations=operations, refresh="wait_for")
            if result.get("errors"):
                raise RuntimeError("Elasticsearch bulk indexing failed; inspect server item errors")

    def search(
        self, query: str, top_k: int = 15, filters: RetrievalFilter | None = None
    ) -> list[RetrievedCandidate]:
        if top_k <= 0 or not query.strip():
            return []
        response = self.client.search(
            index=self.index_name, size=top_k, query=build_elasticsearch_query(query, filters)
        )
        candidates = []
        for hit in response["hits"]["hits"]:
            chunk = KnowledgeChunk.model_validate(hit["_source"])
            if filters is None or filters.matches(chunk):
                candidates.append(
                    RetrievedCandidate(
                        chunk=chunk,
                        bm25_rank=len(candidates) + 1,
                        bm25_score=float(hit["_score"] or 0),
                    )
                )
        return candidates

    def close(self):
        self.client.close()
