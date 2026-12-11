"""Reranking with isolated copies, bounded transient retries and optional fallback."""

import logging
import math
from collections import Counter
from typing import Protocol

import httpx
import numpy as np
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from alix_common.logging import track_stage
from projects.tutor_agent.knowledge.models import RetrievedCandidate

from .tokenizer import bilingual_tokenize

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: list[RetrievedCandidate], top_n: int = 5
    ) -> list[RetrievedCandidate]: ...


class LexicalOverlapReranker:
    def rerank(
        self, query: str, candidates: list[RetrievedCandidate], top_n: int = 5
    ) -> list[RetrievedCandidate]:
        if not candidates or top_n <= 0:
            return []
        query_tokens = set(bilingual_tokenize(query))
        token_sets = [set(bilingual_tokenize(c.chunk.indexed_text)) for c in candidates]
        frequencies = Counter(token for tokens in token_sets for token in tokens)
        idf = {
            token: 1 + math.log((len(candidates) + 1) / (frequencies[token] + 1))
            for token in query_tokens
        }
        denominator = sum(idf.values()) or 1
        scored = []
        for candidate, tokens in zip(candidates, token_sets, strict=True):
            coverage = sum(idf[token] for token in query_tokens & tokens) / denominator
            phrase = float(
                bool(query.strip())
                and query.strip().lower() in candidate.chunk.indexed_text.lower()
            )
            score = coverage + 0.3 * phrase + candidate.rrf_score * 0.01
            scored.append(
                candidate.model_copy(update={"rerank_score": score, "final_score": score})
            )
        return sorted(scored, key=lambda c: (-c.final_score, -c.rrf_score, c.chunk.chunk_id))[
            :top_n
        ]


def _transient(exc: BaseException) -> bool:
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)) or (
        isinstance(exc, httpx.HTTPStatusError)
        and (exc.response.status_code == 429 or exc.response.status_code >= 500)
    )


_DEFAULT_FALLBACK = object()


class DashScopeGTEReranker:
    endpoint = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"

    def __init__(
        self,
        api_key: str,
        model: str = "gte-rerank",
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 30,
        fallback_reranker: Reranker | None = _DEFAULT_FALLBACK,
    ):
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self._owns_client = http_client is None
        self.client = http_client if http_client is not None else httpx.Client()
        self.fallback_reranker = (
            LexicalOverlapReranker()
            if fallback_reranker is _DEFAULT_FALLBACK
            else fallback_reranker
        )

    def rerank(
        self, query: str, candidates: list[RetrievedCandidate], top_n: int = 5
    ) -> list[RetrievedCandidate]:
        if not candidates or top_n <= 0:
            return []
        top_n = min(top_n, len(candidates))
        payload = {
            "model": self.model,
            "input": {"query": query, "documents": [c.chunk.indexed_text for c in candidates]},
            "parameters": {"top_n": top_n, "return_documents": False},
        }

        def request():
            response = self.client.post(
                self.endpoint,
                json=payload,
                timeout=self.timeout,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            response.raise_for_status()
            return response.json()

        try:
            with track_stage(logger, "retrieval.rerank.dashscope", count=len(candidates)):
                data = Retrying(
                    stop=stop_after_attempt(3),
                    wait=wait_exponential(multiplier=0.5, max=4),
                    retry=retry_if_exception(_transient),
                    reraise=True,
                )(request)
        except httpx.HTTPError as exc:
            if self.fallback_reranker is None or not _transient(exc):
                raise
            logger.warning(
                "Reranker unavailable; using fallback", extra={"error_code": type(exc).__name__}
            )
            return self.fallback_reranker.rerank(query, candidates, top_n)
        results, seen = [], set()
        for item in data["output"]["results"]:
            index, score = item["index"], float(item["relevance_score"])
            if (
                not isinstance(index, int)
                or not 0 <= index < len(candidates)
                or index in seen
                or not math.isfinite(score)
            ):
                raise ValueError("Invalid reranker result index or score")
            seen.add(index)
            results.append(
                candidates[index].model_copy(update={"rerank_score": score, "final_score": score})
            )
        return sorted(results, key=lambda c: (-c.final_score, -c.rrf_score))[:top_n]

    def close(self):
        if self._owns_client:
            self.client.close()


class HuggingFaceBGEReranker:
    def __init__(
        self, model: str = "BAAI/bge-reranker-v2-m3", *, device: str = "cpu", cache_dir=None
    ):
        self.model_name, self.device, self.cache_dir = model, device, cache_dir
        self._model = None

    def rerank(
        self, query: str, candidates: list[RetrievedCandidate], top_n: int = 5
    ) -> list[RetrievedCandidate]:
        if not candidates or top_n <= 0:
            return []
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "Install sentence-transformers to use HuggingFaceBGEReranker"
                ) from exc
            self._model = CrossEncoder(
                self.model_name, device=self.device, cache_folder=self.cache_dir
            )
        scores = np.asarray(
            self._model.predict([(query, c.chunk.indexed_text) for c in candidates])
        ).reshape(-1)
        if len(scores) != len(candidates) or not np.isfinite(scores).all():
            raise ValueError("Invalid local reranker scores")
        scored = [
            c.model_copy(update={"rerank_score": float(s), "final_score": float(s)})
            for c, s in zip(candidates, scores, strict=True)
        ]
        return sorted(scored, key=lambda c: (-c.final_score, -c.rrf_score))[:top_n]
