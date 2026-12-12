"""Dense + BM25 recall, weighted reciprocal rank fusion, and provenance-rich reranking."""

import logging
import time

from pydantic import BaseModel

from alix_common.logging import track_stage
from projects.tutor_agent.knowledge.models import RetrievalFilter, RetrievedCandidate

from .bm25_store import LexicalStore
from .embedders import Embedder
from .reranker import Reranker
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class HybridRetrievalResponse(BaseModel):
    candidates: list[RetrievedCandidate]
    stage_timings_ms: dict[str, float]


class HybridRetrievalPipeline:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_store: LexicalStore,
        reranker: Reranker | None = None,
        *,
        rrf_k: int = 60,
        dense_weight: float = 1,
        bm25_weight: float = 1,
        weak_tag_boost: float = 0.15,
        rerank_pool_size: int = 15,
        max_chunks_per_doc: int | None = None,
    ):
        if rrf_k < 1 or min(dense_weight, bm25_weight, weak_tag_boost) < 0 or rerank_pool_size < 1:
            raise ValueError("Invalid fusion weights, rrf_k, or rerank pool size")
        if max_chunks_per_doc is not None and max_chunks_per_doc < 1:
            raise ValueError("max_chunks_per_doc must be positive")
        self.max_chunks_per_doc = max_chunks_per_doc
        self.embedder, self.vector_store, self.bm25_store = embedder, vector_store, bm25_store
        self.reranker = reranker
        self.rrf_k, self.dense_weight, self.bm25_weight = rrf_k, dense_weight, bm25_weight
        self.weak_tag_boost, self.rerank_pool_size = weak_tag_boost, rerank_pool_size

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        dense_top_k: int = 15,
        bm25_top_k: int = 15,
        filters: RetrievalFilter | None = None,
    ) -> HybridRetrievalResponse:
        timings = {}
        if top_k <= 0 or not query.strip():
            return HybridRetrievalResponse(candidates=[], stage_timings_ms=timings)
        total_start = time.perf_counter()

        def stage(name, operation):
            start = time.perf_counter()
            with track_stage(logger, f"retrieval.{name}"):
                result = operation()
            timings[name] = (time.perf_counter() - start) * 1000
            return result

        vector = stage("embedding", lambda: self.embedder.embed_query(query))
        dense = stage("dense", lambda: self.vector_store.search(vector, dense_top_k, filters))
        lexical = stage("bm25", lambda: self.bm25_store.search(query, bm25_top_k, filters))

        def fuse():
            merged = {}
            for channel, candidates, weight in (
                ("dense", dense, self.dense_weight),
                ("bm25", lexical, self.bm25_weight),
            ):
                seen = set()
                for rank, candidate in enumerate(candidates, 1):
                    key = candidate.chunk.chunk_id
                    if key in seen or (
                        filters is not None and not filters.matches(candidate.chunk)
                    ):
                        continue
                    seen.add(key)
                    if key not in merged:
                        merged[key] = RetrievedCandidate(chunk=candidate.chunk)
                    item = merged[key]
                    setattr(item, f"{channel}_rank", rank)
                    setattr(item, f"{channel}_score", getattr(candidate, f"{channel}_score"))
                    item.rrf_score += weight / (self.rrf_k + rank)
            for item in merged.values():
                if filters is not None and set(filters.boost_grammar_tags or []) & set(
                    item.chunk.grammar_tags
                ):
                    item.rrf_score *= 1 + self.weak_tag_boost
                item.final_score = item.rrf_score
            return sorted(merged.values(), key=lambda c: (-c.rrf_score, c.chunk.chunk_id))

        fused = stage("fusion", fuse)
        if self.reranker is not None:
            pool = fused[: max(self.rerank_pool_size, top_k)]
            results = stage(
                "rerank",
                lambda: self.reranker.rerank(
                    query, pool, len(pool) if self.max_chunks_per_doc else top_k
                ),
            )
        else:
            results = fused[:top_k]
        if self.max_chunks_per_doc:
            diverse, counts = [], {}
            for candidate in results:
                doc = candidate.chunk.doc_id
                if counts.get(doc, 0) < self.max_chunks_per_doc:
                    diverse.append(candidate)
                    counts[doc] = counts.get(doc, 0) + 1
                if len(diverse) == top_k:
                    break
            results = diverse
        timings["total"] = (time.perf_counter() - total_start) * 1000
        return HybridRetrievalResponse(candidates=results, stage_timings_ms=timings)
