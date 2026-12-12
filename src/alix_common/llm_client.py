"""OpenAI-compatible provider routing with one bounded application retry policy."""

import logging
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from alix_common.logging import track_stage
from alix_common.settings import AlixSettings

logger = logging.getLogger(__name__)


class LLMProvider(str, Enum):
    DASHSCOPE = "dashscope"
    DEEPSEEK = "deepseek"
    VLLM = "vllm"


class LLMClientRouter:
    def __init__(
        self,
        settings: AlixSettings,
        *,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        sync_client_factory: Callable[..., OpenAI] = OpenAI,
        async_client_factory: Callable[..., AsyncOpenAI] = AsyncOpenAI,
    ) -> None:
        self.settings = settings
        self.timeout = timeout
        self._http_client = http_client
        self._async_http_client = async_http_client
        self._sync_client_factory = sync_client_factory
        self._async_client_factory = async_client_factory
        self._sync_clients: dict[LLMProvider, OpenAI] = {}
        self._async_clients: dict[LLMProvider, AsyncOpenAI] = {}

    def _provider_config(self, provider: LLMProvider) -> tuple[str, str, str]:
        provider = LLMProvider(provider)
        settings = self.settings
        if provider is LLMProvider.DASHSCOPE:
            secret = settings.dashscope_api_key
            return (
                settings.dashscope_base_url,
                secret.get_secret_value() if secret is not None else "",
                settings.dashscope_chat_model,
            )
        if provider is LLMProvider.DEEPSEEK:
            secret = settings.deepseek_api_key
            return (
                settings.deepseek_base_url,
                secret.get_secret_value() if secret is not None else "",
                settings.deepseek_chat_model,
            )
        return (
            settings.vllm_base_url,
            settings.vllm_api_key.get_secret_value(),
            settings.vllm_model_name,
        )

    def is_configured(self, provider: LLMProvider) -> bool:
        return bool(self._provider_config(provider)[1].strip())

    def _client_options(self, provider: LLMProvider) -> dict[str, Any]:
        base_url, api_key, _ = self._provider_config(provider)
        if not api_key.strip():
            raise ValueError(f"{provider.value.upper()}_API_KEY is missing or empty")
        # The SDK also retries by default. Disable it so three attempts means
        # exactly three HTTP requests, with no retries for authentication errors.
        return {"base_url": base_url, "api_key": api_key, "timeout": self.timeout, "max_retries": 0}

    def get_sync_client(self, provider: LLMProvider) -> OpenAI:
        provider = LLMProvider(provider)
        if provider not in self._sync_clients:
            options = self._client_options(provider)
            if self._http_client is not None:
                options["http_client"] = self._http_client
            self._sync_clients[provider] = self._sync_client_factory(**options)
        return self._sync_clients[provider]

    def get_async_client(self, provider: LLMProvider) -> AsyncOpenAI:
        provider = LLMProvider(provider)
        if provider not in self._async_clients:
            options = self._client_options(provider)
            if self._async_http_client is not None:
                options["http_client"] = self._async_http_client
            self._async_clients[provider] = self._async_client_factory(**options)
        return self._async_clients[provider]

    def chat_completion(
        self,
        provider: LLMProvider,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        *,
        max_attempts: int = 3,
    ) -> str:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        provider = LLMProvider(provider)
        with track_stage(logger, stage=f"llm.{provider.value}.chat"):
            client = self.get_sync_client(provider)
            selected_model = model if model is not None else self._provider_config(provider)[2]
            retrying = Retrying(
                stop=stop_after_attempt(max_attempts),
                wait=wait_exponential(multiplier=0.5, max=4),
                retry=retry_if_exception_type(
                    (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)
                ),
                reraise=True,
            )
            response = retrying(
                client.chat.completions.create,
                model=selected_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""

    def ping_provider(self, provider: LLMProvider) -> dict[str, Any]:
        provider = LLMProvider(provider)
        result: dict[str, Any] = {
            "provider": provider.value,
            "configured": self.is_configured(provider),
            "ok": False,
            "model": self._provider_config(provider)[2],
            "latency_ms": None,
            "detail": "API key is missing or empty",
        }
        if not result["configured"]:
            return result
        start = time.perf_counter()
        try:
            self.chat_completion(
                provider,
                [{"role": "user", "content": "Reply with OK."}],
                temperature=0.0,
                max_tokens=8,
            )
        except (OpenAIError, httpx.HTTPError, ValueError, IndexError) as exc:
            # Provider messages can echo credentials or user data. Report a useful
            # type/status summary without printing the untrusted response body.
            status = getattr(exc, "status_code", None)
            result["detail"] = type(exc).__name__
            if status is not None:
                result["detail"] += f" (HTTP {status})"
        else:
            result.update(ok=True, detail="Chat completion succeeded")
        result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        return result

    def close(self) -> None:
        """Close cached synchronous SDK clients and their HTTP transports."""
        for client in self._sync_clients.values():
            client.close()
        self._sync_clients.clear()

    async def aclose(self) -> None:
        """Close cached asynchronous SDK clients and their HTTP transports."""
        for client in self._async_clients.values():
            await client.close()
        self._async_clients.clear()
