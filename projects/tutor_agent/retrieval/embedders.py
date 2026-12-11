"""Normalized embeddings: deterministic offline, compatible HTTP, or lazy BGE."""

import hashlib
import logging
from typing import Protocol

import httpx
import numpy as np
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from alix_common.logging import track_stage

from .tokenizer import bilingual_tokenize

logger = logging.getLogger(__name__)


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("Vectors must be finite")
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LocalHashNgramEmbedder:
    def __init__(self, dim: int = 384):
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = bilingual_tokenize(text)
            features = [(f"w:{token}", 1.0) for token in tokens]
            for token in tokens:
                if token.isascii():
                    padded = f"^{token}$"
                    features.extend(
                        (f"c:{padded[i : i + 3]}", 0.25) for i in range(len(padded) - 2)
                    )
            for feature, weight in features:
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                vectors[row, bucket] += weight if digest[4] & 1 else -weight
        return normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        api_key: str = "EMPTY",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "text-embedding-v3",
        batch_size: int = 10,
        timeout: float = 30,
        *,
        client=None,
        http_client: httpx.Client | None = None,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = min(batch_size, 10)
        self.model = model
        self._owns_client = client is None
        self.client = (
            client
            if client is not None
            else OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
                http_client=http_client,
            )
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = []
        with track_stage(logger, "retrieval.embedding", count=len(texts), model=self.model):
            retrying = Retrying(
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=0.5, max=4),
                retry=retry_if_exception_type(
                    (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
                ),
                reraise=True,
            )
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                response = retrying(self.client.embeddings.create, model=self.model, input=batch)
                data = sorted(response.data, key=lambda item: item.index)
                if [item.index for item in data] != list(range(len(batch))):
                    raise ValueError("Embedding response indices do not match batch")
                vectors.extend(item.embedding for item in data)
        return (
            normalize(np.asarray(vectors, dtype=np.float32))
            if vectors
            else np.empty((0, 0), np.float32)
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]

    def close(self):
        if self._owns_client:
            self.client.close()


class HuggingFaceBGEEmbedder:
    """Optional sentence-transformers dependency is imported only on first use."""

    def __init__(self, model: str = "BAAI/bge-m3", *, device: str = "cpu", cache_dir=None):
        self.model_name, self.device, self.cache_dir = model, device, cache_dir
        self._model = None

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Install sentence-transformers to use HuggingFaceBGEEmbedder"
                ) from exc
            self._model = SentenceTransformer(
                self.model_name, device=self.device, cache_folder=self.cache_dir
            )
        return normalize(
            self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        )

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]
