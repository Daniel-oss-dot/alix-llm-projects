"""Phase 0 contracts, exercised without live providers or real external mounts."""

import asyncio
import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
)
from tenacity import wait_none

from alix_common import AlixSettings, StorageNotMountedError, get_settings
from alix_common import llm_client as llm_module
from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import (
    HumanReadableFormatter,
    JSONFormatter,
    get_request_id,
    request_context,
    set_request_id,
    setup_logging,
    track_stage,
)
from scripts import check_env


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    for name in tuple(os.environ):
        if name.startswith(("ALIX_", "DASHSCOPE_", "DEEPSEEK_", "VLLM_")) or name == "HF_HOME":
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(llm_module, "wait_exponential", lambda **kwargs: wait_none())


@pytest.fixture
def logged_output():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JSONFormatter())
    logger = logging.getLogger("foundation.test")
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    yield logger, stream
    logger.removeHandler(handler)
    logger.setLevel(previous_level)
    logger.propagate = previous_propagate
    handler.close()


@pytest.fixture
def router_factory():
    routers = []

    def make(handler, **settings_overrides):
        settings = AlixSettings(_env_file=None, **settings_overrides)
        client = httpx.Client(transport=httpx.MockTransport(handler))
        router = LLMClientRouter(settings, http_client=client)
        routers.append((router, client))
        return router

    yield make
    for router, client in routers:
        router.close()
        client.close()


def completion_response(content="Hello!"):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "mock-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def error_response(status):
    return httpx.Response(status, json={"error": {"message": "mock failure", "type": "test"}})


def test_settings_defaults_and_resolved_directories(tmp_path):
    settings = get_settings()
    assert settings.alix_env == "development"
    assert settings.alix_log_level == "INFO"
    assert settings.alix_log_json is False
    assert settings.alix_require_mounted_volume is False
    assert settings.dashscope_api_key is None
    assert settings.deepseek_api_key is None
    assert settings.dashscope_base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert settings.dashscope_chat_model == "qwen2.5-7b-instruct"
    assert settings.dashscope_embedding_model == "text-embedding-v3"
    assert settings.deepseek_base_url == "https://api.deepseek.com/v1"
    assert settings.deepseek_chat_model == "deepseek-chat"
    assert settings.vllm_base_url == "http://127.0.0.1:8000/v1"
    assert settings.vllm_api_key.get_secret_value() == "EMPTY"
    assert settings.vllm_model_name == "alix-feedback-qwen2.5-7b"
    assert settings.storage_dir == tmp_path / "storage"
    assert not settings.storage_dir.exists()
    assert settings.ensure_storage_ready() == settings.storage_dir
    assert settings.ensure_storage_ready() == settings.storage_dir  # Idempotent.
    for name in ("datasets", "milvus", "hf_cache", "artifacts", "logs"):
        assert (settings.storage_dir / name).is_dir()
    assert settings.datasets_dir == settings.storage_dir / "datasets"
    assert settings.milvus_dir == settings.storage_dir / "milvus"
    assert settings.hf_cache_dir == settings.storage_dir / "hf_cache"
    assert settings.artifacts_dir == settings.storage_dir / "artifacts"
    assert settings.storage_logs_dir == settings.storage_dir / "logs"
    assert os.environ["HF_HOME"] == str(settings.hf_cache_dir)


def test_dotenv_environment_precedence_and_secret_masking(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "ALIX_ENV=staging\nALIX_LOG_JSON=true\nALIX_STORAGE_DIR=./custom\n"
        "DASHSCOPE_API_KEY=private-dash-key\nDEEPSEEK_API_KEY=private-deep-key\n"
        "VLLM_API_KEY=private-local-key\nUNRELATED_SETTING=ignored\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALIX_ENV", "production")
    settings = get_settings()
    assert settings.alix_env == "production"
    assert settings.alix_log_json is True
    assert settings.storage_dir == tmp_path / "custom"
    for secret in ("private-dash-key", "private-deep-key", "private-local-key"):
        assert secret not in repr(settings)
        assert secret not in settings.model_dump_json()
    monkeypatch.setenv("ALIX_ENV", "changed")
    assert get_settings().alix_env == "changed"


def test_storage_expands_home_and_normalizes_path(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    settings = AlixSettings(alix_storage_dir="~/data/../data/nested")
    assert settings.ensure_storage_ready() == tmp_path / "data" / "nested"


@pytest.mark.parametrize("existing", ["preconfigured-hf", ""])
def test_existing_hf_home_is_preserved(monkeypatch, existing):
    monkeypatch.setenv("HF_HOME", existing)
    AlixSettings().ensure_storage_ready()
    assert os.environ["HF_HOME"] == existing


def test_hf_environment_configuration_can_be_disabled():
    AlixSettings().ensure_storage_ready(configure_hf_env=False)
    assert "HF_HOME" not in os.environ


@pytest.mark.parametrize("mount_exists", [False, True])
def test_unmounted_macos_volume_never_calls_mkdir(monkeypatch, mount_exists):
    mount_root = Path("/Volumes/__non_existent_test_drive__")
    original_exists = Path.exists
    monkeypatch.setattr(
        Path, "exists", lambda path: mount_exists if path == mount_root else original_exists(path)
    )
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: pytest.fail("mkdir before guard"))
    settings = AlixSettings(alix_storage_dir=mount_root / "alix-data")
    with pytest.raises(StorageNotMountedError, match="未检测到外置数据盘挂载点") as exc:
        settings.ensure_storage_ready()
    assert "请先接入移动固态硬盘" in str(exc.value)
    assert "not mounted" in str(exc.value)
    assert "HF_HOME" not in os.environ


@pytest.mark.parametrize("root_mounted", [False, True])
def test_require_mount_rejects_plain_folder_and_root(monkeypatch, tmp_path, root_mounted):
    monkeypatch.setattr(os.path, "ismount", lambda path: root_mounted and Path(path) == Path("/"))
    target = tmp_path / "not-created"
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: pytest.fail("mkdir before guard"))
    with pytest.raises(StorageNotMountedError, match="non-root mounted ancestor"):
        AlixSettings(
            alix_storage_dir=target, alix_require_mounted_volume=True
        ).ensure_storage_ready()
    assert not target.exists()


def test_mounted_macos_volume_creates_all_directories(monkeypatch, tmp_path):
    mount_root = Path("/Volumes/__simulated_test_drive__")
    target = mount_root / "alix-data"
    original_exists, original_mkdir = Path.exists, Path.mkdir
    created = []

    def mapped_mkdir(path, *args, **kwargs):
        if path.is_relative_to(mount_root):
            created.append(path)
            path = tmp_path / "volume" / path.relative_to(mount_root)
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(
        Path, "exists", lambda path: True if path == mount_root else original_exists(path)
    )
    monkeypatch.setattr(os.path, "ismount", lambda path: Path(path) == mount_root)
    monkeypatch.setattr(Path, "mkdir", mapped_mkdir)
    settings = AlixSettings(alix_storage_dir=target, alix_require_mounted_volume=True)
    assert settings.ensure_storage_ready() == target
    assert set(created) == {
        target,
        *(target / name for name in ("datasets", "milvus", "hf_cache", "artifacts", "logs")),
    }
    for name in ("datasets", "milvus", "hf_cache", "artifacts", "logs"):
        assert (tmp_path / "volume" / "alix-data" / name).is_dir()
    assert os.environ["HF_HOME"] == str(target / "hf_cache")


def test_storage_directory_itself_can_be_mount(monkeypatch, tmp_path):
    monkeypatch.setattr(os.path, "ismount", lambda path: Path(path) == tmp_path)
    settings = AlixSettings(alix_storage_dir=tmp_path, alix_require_mounted_volume=True)
    assert settings.ensure_storage_ready() == tmp_path


def test_symlink_into_unmounted_volume_is_guarded(monkeypatch, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to("/Volumes/__non_existent_test_drive__/data", target_is_directory=True)
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: pytest.fail("mkdir before guard"))
    with pytest.raises(StorageNotMountedError):
        AlixSettings(alix_storage_dir=alias).ensure_storage_ready()


def test_request_context_nesting_generation_and_exception_reset():
    original = get_request_id()
    assert original == "-"
    with request_context("outer"):
        assert set_request_id("manual") == "manual"
        assert get_request_id() == "manual"
        with request_context() as generated:
            assert len(generated) == 12
            int(generated, 16)
            assert get_request_id() == generated
        assert get_request_id() == "manual"
        with pytest.raises(RuntimeError), request_context("inner"):
            raise RuntimeError("reset")
        assert get_request_id() == "manual"
        assert len(set_request_id()) == 12
        with request_context(""):
            assert get_request_id() == ""
    assert get_request_id() == original


async def test_request_context_isolated_between_async_tasks():
    async def task(value):
        with request_context(value):
            await asyncio.sleep(0)
            return get_request_id()

    assert await asyncio.gather(task("one"), task("two")) == ["one", "two"]
    assert get_request_id() == "-"


def test_json_stage_logs_success_and_failure(logged_output, monkeypatch):
    logger, stream = logged_output
    ticks = iter([1.0, 1.123456, 2.0, 2.001234])
    monkeypatch.setattr("alix_common.logging.time.perf_counter", lambda: next(ticks))
    with request_context("request-123"):
        with track_stage(logger, "retrieval", count=3):
            pass
        with pytest.raises(ValueError, match="boom"), track_stage(logger, "generation"):
            raise ValueError("boom")
    success, failure = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert success["request_id"] == failure["request_id"] == "request-123"
    assert success["stage"] == "retrieval"
    assert success["elapsed_ms"] == 123.46
    assert success["level"] == "INFO"
    assert success["extra_data"] == {"count": 3}
    assert "error_code" not in success
    assert failure["stage"] == "generation"
    assert failure["elapsed_ms"] == 1.23
    assert failure["level"] == "ERROR"
    assert failure["error_code"] == "ValueError"
    assert success["timestamp"].endswith("+00:00")
    assert success["logger"] == "foundation.test"
    assert success["message"]


def test_json_escapes_multiline_messages_and_tracebacks(logged_output):
    logger, stream = logged_output
    try:
        raise ValueError("line one\nline two")
    except ValueError:
        logger.exception("failed\nwith details", extra={"extra_data": {"path": Path("data")}})
    lines = stream.getvalue().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["request_id"] == "-"
    assert record["message"] == "failed\nwith details"
    assert "ValueError" in record["exception"]
    assert record["extra_data"] == {"path": "data"}


def test_human_formatter_and_logging_setup(monkeypatch):
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "finished %s", ("task",), None)
    record.stage, record.elapsed_ms = "test.stage", 1.25
    with request_context("readable"):
        text = HumanReadableFormatter().format(record)
    assert "[request_id=readable]" in text
    assert "stage=test.stage" in text
    assert "elapsed_ms=1.25" in text
    assert "finished task" in text
    calls = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.append(kwargs))
    setup_logging("debug", json_output=True)
    setup_logging()
    assert calls[0]["level"] == "DEBUG"
    assert isinstance(calls[0]["handlers"][0].formatter, JSONFormatter)
    assert isinstance(calls[1]["handlers"][0].formatter, HumanReadableFormatter)
    assert all(call["force"] for call in calls)


@pytest.mark.parametrize("provider", [LLMProvider.DASHSCOPE, LLMProvider.DEEPSEEK])
@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_keys_fail_without_requests(router_factory, provider, key):
    router = router_factory(
        lambda request: pytest.fail("network called without credentials"),
        **{f"{provider.value}_api_key": key},
    )
    with pytest.raises(ValueError, match=f"{provider.value.upper()}_API_KEY"):
        router.chat_completion(provider, [{"role": "user", "content": "Hi"}])
    with pytest.raises(ValueError):
        router.get_async_client(provider)
    assert router.ping_provider(provider) == {
        "provider": provider.value,
        "configured": False,
        "ok": False,
        "model": router._provider_config(provider)[2],
        "latency_ms": None,
        "detail": "API key is missing or empty",
    }


@pytest.mark.parametrize("provider", list(LLMProvider))
def test_completion_routing_payload_and_client_reuse(router_factory, provider):
    requests = []

    def handle(request):
        requests.append(request)
        return completion_response()

    router = router_factory(handle, dashscope_api_key="dash-key", deepseek_api_key="deep-key")
    messages = [{"role": "user", "content": "Hi"}]
    assert router.chat_completion(provider, messages) == "Hello!"
    base_url, key, model = router._provider_config(provider)
    request = requests[0]
    assert str(request.url) == base_url + "/chat/completions"
    assert request.headers["authorization"] == f"Bearer {key}"
    assert json.loads(request.content) == {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    assert router.get_sync_client(provider) is router.get_sync_client(provider)
    assert router.get_sync_client(provider).timeout == 30.0
    assert router.get_sync_client(provider).max_retries == 0
    assert (
        router.chat_completion(provider, messages, model="override", temperature=0.7, max_tokens=32)
        == "Hello!"
    )
    payload = json.loads(requests[-1].content)
    assert (payload["model"], payload["temperature"], payload["max_tokens"]) == (
        "override",
        0.7,
        32,
    )


def test_null_completion_content_returns_empty_string(router_factory):
    router = router_factory(lambda request: completion_response(None))
    assert router.chat_completion(LLMProvider.VLLM, []) == ""


@pytest.mark.parametrize("status", [500, 429])
def test_transient_http_errors_retry_twice_then_succeed(router_factory, status):
    attempts = []

    def handle(request):
        attempts.append(request)
        return error_response(status) if len(attempts) < 3 else completion_response("Recovered")

    router = router_factory(handle)
    assert router.chat_completion(LLMProvider.VLLM, []) == "Recovered"
    assert len(attempts) == 3


@pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.ConnectError])
def test_transport_errors_retry_and_recover(router_factory, error_type):
    attempts = []

    def handle(request):
        attempts.append(request)
        if len(attempts) < 3:
            raise error_type("temporary", request=request)
        return completion_response()

    assert router_factory(handle).chat_completion(LLMProvider.VLLM, []) == "Hello!"
    assert len(attempts) == 3


@pytest.mark.parametrize("status,exception", [(401, AuthenticationError), (400, BadRequestError)])
def test_nonretryable_http_errors_fail_immediately(router_factory, status, exception):
    attempts = []

    def handle(request):
        attempts.append(request)
        return error_response(status)

    with pytest.raises(exception):
        router_factory(handle).chat_completion(LLMProvider.VLLM, [])
    assert len(attempts) == 1


@pytest.mark.parametrize("failure", ["server", "timeout", "connection"])
def test_retry_exhaustion_reraises_original_error(router_factory, failure):
    attempts = []

    def handle(request):
        attempts.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if failure == "connection":
            raise httpx.ConnectError("connection", request=request)
        return error_response(500)

    exception = {
        "server": InternalServerError,
        "timeout": APITimeoutError,
        "connection": APIConnectionError,
    }[failure]
    with pytest.raises(exception):
        router_factory(handle).chat_completion(LLMProvider.VLLM, [])
    assert len(attempts) == 3


@pytest.mark.parametrize("status", [200, 401, 500])
def test_ping_reports_status_latency_and_safe_detail(router_factory, status):
    def handle(request):
        if status == 200:
            return completion_response("OK")
        return httpx.Response(status, json={"error": {"message": "private-key"}})

    router = router_factory(handle, dashscope_api_key="private-key")
    result = router.ping_provider(LLMProvider.DASHSCOPE)
    assert result["provider"] == "dashscope"
    assert result["configured"] is True
    assert result["ok"] is (status == 200)
    assert result["model"] == "qwen2.5-7b-instruct"
    assert isinstance(result["latency_ms"], float)
    assert result["latency_ms"] >= 0
    assert "private-key" not in result["detail"]
    if status != 200:
        assert f"HTTP {status}" in result["detail"]


def test_custom_client_factories_receive_timeout_and_no_sdk_retries():
    calls = []

    def factory(**options):
        calls.append(options)
        return object()

    router = LLMClientRouter(
        AlixSettings(), timeout=7.5, sync_client_factory=factory, async_client_factory=factory
    )
    assert router.get_sync_client(LLMProvider.VLLM) is router.get_sync_client(LLMProvider.VLLM)
    assert router.get_async_client(LLMProvider.VLLM) is router.get_async_client(LLMProvider.VLLM)
    assert len(calls) == 2
    for options in calls:
        assert options == {
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "EMPTY",
            "timeout": 7.5,
            "max_retries": 0,
        }


async def test_async_http_client_injection_and_cleanup():
    requests = []

    def handle(request):
        requests.append(request)
        return completion_response("Async reply")

    transport = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    router = LLMClientRouter(AlixSettings(), async_http_client=transport, timeout=4.0)
    try:
        client = router.get_async_client(LLMProvider.VLLM)
        assert client.timeout == 4.0
        assert client.max_retries == 0
        result = await client.chat.completions.create(
            model="async-model", messages=[{"role": "user", "content": "Hello"}]
        )
        assert result.choices[0].message.content == "Async reply"
        assert len(requests) == 1
    finally:
        await router.aclose()
    assert transport.is_closed
    assert not router._async_clients


def test_sync_client_cleanup(router_factory):
    router = router_factory(lambda request: completion_response())
    client = router.get_sync_client(LLMProvider.VLLM)
    router.close()
    assert client.is_closed()
    assert not router._sync_clients


@pytest.mark.parametrize("ping", [False, True])
def test_cli_checks_storage_and_skips_unconfigured_providers(monkeypatch, capsys, ping):
    monkeypatch.setattr(check_env, "setup_logging", lambda *args: None)
    monkeypatch.setattr(
        LLMClientRouter, "ping_provider", lambda *args: pytest.fail("unconfigured provider pinged")
    )
    assert check_env.main(["--ping-llm"] if ping else []) == 0
    output = capsys.readouterr().out
    for label in ("Storage:", "Datasets:", "Milvus:", "Hugging Face cache:", "Artifacts:", "Logs:"):
        assert label in output
    assert "Free disk space:" in output
    assert "DASHSCOPE_API_KEY: not configured" in output
    assert "DEEPSEEK_API_KEY: not configured" in output


@pytest.mark.parametrize("ping_ok", [False, True])
def test_cli_masking_ping_status_and_exit_code(monkeypatch, capsys, ping_ok):
    monkeypatch.setattr(check_env, "setup_logging", lambda *args: None)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "private-cli-secret")
    providers = []

    def ping(self, provider):
        providers.append(provider)
        return {"ok": ping_ok, "model": "test", "latency_ms": 2.0, "detail": "mock ping"}

    monkeypatch.setattr(LLMClientRouter, "ping_provider", ping)
    assert check_env.main([]) == 0
    assert providers == []
    assert check_env.main(["--ping-llm"]) == (0 if ping_ok else 1)
    assert providers == [LLMProvider.DASHSCOPE]
    output = capsys.readouterr().out
    assert "configured (********)" in output
    assert "private-cli-secret" not in output
    assert "latency_ms=2.0" in output
    assert ("dashscope: OK" if ping_ok else "dashscope: FAILED") in output


def test_cli_reports_mount_failure_without_creating_storage(monkeypatch, capsys):
    monkeypatch.setattr(check_env, "setup_logging", lambda *args: None)
    monkeypatch.setenv("ALIX_STORAGE_DIR", "/Volumes/__non_existent_test_drive__/alix-data")
    monkeypatch.setattr(os.path, "ismount", lambda path: False)
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: pytest.fail("mkdir before guard"))
    assert check_env.main([]) == 1
    assert "未检测到外置数据盘挂载点" in capsys.readouterr().err


def test_cli_invalid_configuration_does_not_echo_input(monkeypatch, capsys):
    monkeypatch.setenv("ALIX_LOG_JSON", "private-invalid-input")
    assert check_env.main([]) == 1
    error = capsys.readouterr().err
    assert "ValidationError" in error
    assert "private-invalid-input" not in error


def test_cli_script_runs_as_documented(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "check_env.py")],
        cwd=tmp_path,
        env={
            **os.environ,
            "ALIX_STORAGE_DIR": str(tmp_path / "cli-storage"),
            "ALIX_REQUIRE_MOUNTED_VOLUME": "false",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Free disk space:" in result.stdout


def test_cli_subprocess_env_overrides_dotenv_mount_requirement(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / ".env").write_text("ALIX_REQUIRE_MOUNTED_VOLUME=true\n", encoding="utf-8")
    assert get_settings().alix_require_mounted_volume is True
    storage_dir = tmp_path / "cli-storage"
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "check_env.py")],
        cwd=tmp_path,
        env={
            **os.environ,
            "ALIX_STORAGE_DIR": str(storage_dir),
            "ALIX_REQUIRE_MOUNTED_VOLUME": "false",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert f"Storage: {storage_dir}" in result.stdout
    assert "Free disk space:" in result.stdout
    assert (storage_dir / "datasets").is_dir()


def test_project_namespaces_import_cleanly():
    import projects.feedback_finetune
    import projects.tutor_agent

    assert projects.feedback_finetune.__doc__
    assert projects.tutor_agent.__doc__
