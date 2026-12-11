# Phase 0 Engineering Specification: Monorepo Foundation & Shared Runtime

## 1. Objective
Establish a clean, GitHub-ready Python monorepo foundation supporting two production-style LLM projects:
1. **Project 1 (`projects/tutor_agent`)**: Alix English Speaking AI Tutor (LangGraph + Hybrid RAG + Learner Profile + MCP + FastAPI SSE).
2. **Project 2 (`projects/feedback_finetune`)**: Alix English Learning Feedback Model Fine-tuning (`Qwen2.5-7B-Instruct` LoRA/QLoRA SFT + DPO + Evaluation + `vLLM` benchmark).

All code committed to Git MUST be free of personal machine paths or secrets, portable across macOS and Linux GPU servers (e.g., AutoDL), and strictly tested.

---

## 2. Directory Layout to Implement

```text
.
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── PROGRESS.md
├── data/
│   └── samples/
│       └── README.md
├── projects/
│   ├── tutor_agent/
│   │   ├── __init__.py
│   │   └── README.md
│   └── feedback_finetune/
│       ├── __init__.py
│       └── README.md
├── scripts/
│   └── check_env.py
├── specs/
│   └── phase0_foundation.md
├── src/
│   └── alix_common/
│       ├── __init__.py
│       ├── settings.py
│       ├── logging.py
│       └── llm_client.py
└── tests/
    └── test_foundation.py
```

---

## 3. Detailed Component Contracts

### 3.1 `.gitignore` & `.env.example`
- `.gitignore` must ignore: `.env`, `.env.*` (except `.env.example`), `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `storage/`, `logs/*.log`, `wandb/`, `checkpoints/`, `*.db`, `*.sqlite*`, `.DS_Store`, `._*`.
- `.env.example` must NOT contain any personal volume names. Provide documented placeholders:
  - `ALIX_ENV=development`
  - `ALIX_LOG_LEVEL=INFO`
  - `ALIX_LOG_JSON=false`
  - `ALIX_STORAGE_DIR=./storage`
  - `ALIX_REQUIRE_MOUNTED_VOLUME=false`
  - `DASHSCOPE_API_KEY=`
  - `DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1`
  - `DASHSCOPE_CHAT_MODEL=qwen2.5-7b-instruct`
  - `DASHSCOPE_EMBEDDING_MODEL=text-embedding-v3`
  - `DEEPSEEK_API_KEY=`
  - `DEEPSEEK_BASE_URL=https://api.deepseek.com/v1`
  - `DEEPSEEK_CHAT_MODEL=deepseek-chat`
  - `VLLM_BASE_URL=http://127.0.0.1:8000/v1`
  - `VLLM_API_KEY=EMPTY`
  - `VLLM_MODEL_NAME=alix-feedback-qwen2.5-7b`

### 3.2 `pyproject.toml`
- Build system: `hatchling` (src-layout exposing `alix_common`, plus editable package discovery so `projects` can be imported cleanly).
- Python requirement: `>=3.11`.
- Dependencies:
  - `pydantic>=2.7.0`
  - `pydantic-settings>=2.3.0`
  - `python-dotenv>=1.0.1`
  - `openai>=1.40.0`
  - `httpx>=0.27.0`
  - `tenacity>=8.3.0`
- Optional / dev dependencies (`[dependency-groups]` `dev` and `[project.optional-dependencies]` `dev`):
  - `pytest>=8.2.0`
  - `pytest-asyncio>=0.23.0`
  - `ruff>=0.5.0`
- Configure `[tool.pytest.ini_options]` (`pythonpath = ["src", "."]`, `asyncio_mode = "auto"`) and `[tool.ruff]` (`line-length = 100`, `target-version = "py311"`).

### 3.3 `src/alix_common/settings.py`
- Define custom exception `StorageNotMountedError(RuntimeError)`.
- Define `AlixSettings(BaseSettings)` using `SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")`:
  - Map all fields from `.env.example` (e.g., `alix_env`, `alix_log_level`, `alix_log_json`, `alix_storage_dir: Path`, `alix_require_mounted_volume: bool`, `dashscope_api_key: SecretStr | None`, `dashscope_base_url: str`, `dashscope_chat_model: str`, `dashscope_embedding_model: str`, `deepseek_api_key: SecretStr | None`, `deepseek_base_url: str`, `deepseek_chat_model: str`, `vllm_base_url: str`, `vllm_api_key: SecretStr`, `vllm_model_name: str`).
- Storage directory properties on `AlixSettings`:
  - `datasets_dir` (`<storage_dir>/datasets`)
  - `milvus_dir` (`<storage_dir>/milvus`)
  - `hf_cache_dir` (`<storage_dir>/hf_cache`)
  - `artifacts_dir` (`<storage_dir>/artifacts`)
  - `storage_logs_dir` (`<storage_dir>/logs`)
- **External Drive Safety Guard (`ensure_storage_ready(self, configure_hf_env: bool = True) -> Path`)**:
  - Resolve path without blindly creating mount roots:
    1. If `storage_dir` starts with `/Volumes/` (macOS external volume convention): extract the volume mount root `/Volumes/<volume_name>` (i.e. `Path("/Volumes") / storage_dir.parts[2]`). Check `mount_root.exists() and os.path.ismount(mount_root)`. If False, raise `StorageNotMountedError` with a clear Chinese & English message (`"未检测到外置数据盘挂载点 ... 请先接入移动固态硬盘"`), **without calling `mkdir`**.
    2. Additionally, if `self.alix_require_mounted_volume` is `True`: walk up `storage_dir` ancestors (excluding `/`) to verify at least one non-root ancestor is an active mount point (`os.path.ismount`), otherwise raise `StorageNotMountedError`.
    3. Only after passing the guard, create `storage_dir` and the 5 subdirectories (`datasets`, `milvus`, `hf_cache`, `artifacts`, `logs`) with `mkdir(parents=True, exist_ok=True)`.
    4. If `configure_hf_env` is True and `HF_HOME` is not set in `os.environ`, set `os.environ["HF_HOME"] = str(self.hf_cache_dir)`.
    5. Return the resolved `storage_dir`.
- Provide `get_settings() -> AlixSettings` factory function.

### 3.4 `src/alix_common/logging.py`
- Implement request-scoped tracing context using `contextvars.ContextVar`:
  - `get_request_id() -> str` (returns current `request_id` or `"-"`).
  - `set_request_id(request_id: str | None = None) -> str` (generates a short UUID hex if `None`).
  - Context manager `request_context(request_id: str | None = None)` that sets and resets the `ContextVar`.
- Structured formatter:
  - JSON formatter (when `json_output=True`): emits single-line JSON with `timestamp`, `level`, `logger`, `request_id`, `message`, and optional `stage`, `elapsed_ms`, `error_code`, `extra_data`.
  - Human-readable formatter (when `json_output=False`): includes `[request_id=...]` and any `stage`/`elapsed_ms`.
- Stage latency timer context manager `track_stage(logger: logging.Logger, stage: str, **metadata)`:
  - Measures `time.perf_counter()` duration in milliseconds (`elapsed_ms`, rounded to 2 decimals).
  - Logs stage completion at `INFO` level with `stage` and `elapsed_ms`; if an exception occurs, logs `ERROR` with `stage`, `elapsed_ms`, and `error_code=type(exc).__name__`, then re-raises.
- Provide `setup_logging(level: str = "INFO", json_output: bool = False) -> None`.

### 3.5 `src/alix_common/llm_client.py`
- Define enum `LLMProvider` (`DASHSCOPE = "dashscope"`, `DEEPSEEK = "deepseek"`, `VLLM = "vllm"`).
- Implement `LLMClientRouter`:
  - Initialized from `AlixSettings` (and accepts an optional custom `httpx.Client` / `httpx.AsyncClient` or client factory for deterministic unit testing without live network calls).
  - Resolves `(base_url, api_key, default_model)` cleanly for each `LLMProvider`. Raises a clear `ValueError` if a required API key for `dashscope` or `deepseek` is missing/empty when attempting to create a client for that provider.
  - Exposes `get_sync_client(provider: LLMProvider) -> OpenAI` and `get_async_client(provider: LLMProvider) -> AsyncOpenAI` with configurable `timeout` (default `30.0` seconds).
  - Exposes `chat_completion(provider: LLMProvider, messages: list[dict[str, str]], model: str | None = None, temperature: float = 0.2, max_tokens: int = 1024) -> str` wrapped with `tenacity` exponential backoff retry (retry up to 3 attempts on `openai.APITimeoutError`, `openai.APIConnectionError`, `openai.RateLimitError`, `openai.InternalServerError`; do NOT retry on `AuthenticationError` or `BadRequestError`), and wrapped with `track_stage` logging (`stage=f"llm.{provider.value}.chat"`).
  - Exposes `ping_provider(provider: LLMProvider) -> dict[str, Any]` returning `{"provider": ..., "configured": bool, "ok": bool, "model": ..., "latency_ms": float | None, "detail": str}` (if API key is not configured, return `configured=False, ok=False` gracefully without raising).

### 3.6 `scripts/check_env.py`
- CLI script supporting `--ping-llm` flag:
  - Loads `AlixSettings`, verifies `ensure_storage_ready()`, prints storage directory paths and free disk space (`shutil.disk_usage`).
  - Reports configuration status of `DASHSCOPE_API_KEY` and `DEEPSEEK_API_KEY` (masked, never printing raw secrets!).
  - When `--ping-llm` is passed, calls `ping_provider` for configured providers (`dashscope`, `deepseek`) and prints latency & status.
  - Exits with `0` if storage check passes (and if `--ping-llm` is passed, all configured providers succeed).

### 3.7 `tests/test_foundation.py`
Write comprehensive unit tests covering:
1. Default `AlixSettings` loading & directory resolution on a temporary directory.
2. **External drive unmounted guard**:
   - Passing a fake `/Volumes/__non_existent_test_drive__/alix-data` MUST raise `StorageNotMountedError` and MUST NOT create any directory.
   - Setting `alix_require_mounted_volume=True` on a plain temp folder (monkeypatching `os.path.ismount` to `False`) MUST raise `StorageNotMountedError`.
   - Monkeypatching `os.path.ismount` to `True` on a simulated volume path allows `ensure_storage_ready()` to create all 5 subdirectories and set `HF_HOME`.
3. `request_context` & `track_stage` logging: verify `request_id`, `stage`, `elapsed_ms`, and exception `error_code` appear in captured JSON log output.
4. `LLMClientRouter`:
   - Missing API key raises `ValueError` on `chat_completion`, and returns `configured=False` on `ping_provider`.
   - Using a mock `httpx.MockTransport` with `OpenAI`: verify successful completion parsing, AND verify `tenacity` retries transient HTTP 500 / 429 twice and succeeds on the 3rd attempt, while HTTP 401 fails immediately on 1st attempt without retry.

---

## 4. Acceptance Criteria
- `uv run pytest` passes 100%.
- `uv run ruff check .` passes with 0 lint errors.
- `uv run python scripts/check_env.py` succeeds cleanly.
- Zero hardcoded personal machine paths (including personal volume names) anywhere in tracked files.
