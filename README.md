# Alix LLM Projects

Python monorepo for an English speaking tutor and a learning-feedback fine-tuning
pipeline. Phase 0 supplies shared settings, safe storage initialization, request
tracing, stage timing, and OpenAI-compatible LLM routing. Phase 1 adds a bilingual
teaching corpus, structure-aware ingestion and hybrid dense/BM25 retrieval with
reranking. Phase 2 adds LangGraph conversations, adaptive learner profiles, Redis
session memory, resilient Function Calling tools, an official MCP server and lesson
reports. Training and the serving API remain planned work.

## Quick start

Requires Python 3.11+ and uv, on macOS or Linux. Run from the repository root:

```sh
# Point uv's cache at a data disk if desired; choose a path on your machine.
export UV_CACHE_DIR="${ALIX_UV_CACHE_DIR:-$HOME/.cache/uv}"
uv sync --cache-dir "$UV_CACHE_DIR" --group dev
cp .env.example .env
uv run --cache-dir "$UV_CACHE_DIR" python scripts/check_env.py
uv run --cache-dir "$UV_CACHE_DIR" pytest
uv run --cache-dir "$UV_CACHE_DIR" ruff check .
```

The editable installation exposes both `alix_common` and `projects` without
manually setting `PYTHONPATH`. `uv sync --extra dev` also installs the dev tools.
Runtime imports and settings loading do not create directories or contact providers.

## Storage and credentials

Edit the ignored `.env`, or supply environment variables (which take precedence).
`ALIX_STORAGE_DIR=./storage` resolves from the current working directory; use an
absolute path for a data disk or Linux GPU server. `ensure_storage_ready()` creates
`datasets`, `milvus`, `hf_cache`, `artifacts`, and `logs` only after its mount checks
pass. macOS paths under `/Volumes/<volume_name>` always require that volume to exist
and be mounted. `ALIX_REQUIRE_MOUNTED_VOLUME=true` additionally requires a mounted
non-root path at or above storage on any platform. It rejects ordinary local folders
when their only mounted ancestor is `/`. Mount the data disk before running commands.

`HF_HOME` defaults to the storage `hf_cache` directory during initialization. An
existing value is preserved, and `configure_hf_env=False` disables this behavior.
Keep datasets, model weights, checkpoints, and generated artifacts out of Git.
See [sample data policy](data/samples/README.md) for small, synthetic fixtures.

Cloud providers are optional. Set `DASHSCOPE_API_KEY` or `DEEPSEEK_API_KEY` locally.
vLLM defaults to a local endpoint with the placeholder token `EMPTY`. Secrets use
`SecretStr`, and the environment check reports masked configuration status. Never
commit real API keys or personal machine paths.

```sh
# Optional: sends small requests to configured cloud providers and can incur charges.
uv run --cache-dir "$UV_CACHE_DIR" python scripts/check_env.py --ping-llm
```

The check exits nonzero on storage/configuration failure or a failed configured
provider ping. Unconfigured providers are skipped; without `--ping-llm`, no network
request is made. Unit tests use mock HTTP transports and require no API keys.

## Knowledge retrieval (Phase 1)

The tutor includes 46 original bilingual documents and 184 structured chunks,
persisted local dense/BM25 indexes, optional Milvus/Elasticsearch server adapters,
and offline/cloud/lazy Hugging Face embedding and reranking adapters.

```sh
.venv/bin/python scripts/ingest_and_query_kb.py --offline --run-eval
.venv/bin/python scripts/ingest_and_query_kb.py --embedder local --reranker lexical \
  --query '酒店超售怎么用英语投诉' --max-cefr B1 --source-type scenario_dialogue
.venv/bin/pytest
.venv/bin/ruff check .
```

The fixed 20-query offline benchmark achieves document Recall@5 **1.000** (target
0.85). It includes questions requiring two relevant documents, not just one hit.
Set storage through `ALIX_STORAGE_DIR` or `--storage-dir`; the mounted-volume guard
still applies. See the [tutor guide](projects/tutor_agent/README.md) for filter
semantics, persistence, server adapters, cloud model configuration and evaluation
limits. Existing environments can use `.venv/bin/` directly without syncing.

## Stateful tutor and MCP (Phase 2)

Use the existing virtualenv directly; no dependency sync is needed:

```sh
.venv/bin/python scripts/run_tutor_demo.py --offline --generate-report
.venv/bin/python scripts/run_tutor_demo.py --offline --cefr A2 \
  --message 'Not only 倒装句怎么用' --session-id beginner --generate-report
.venv/bin/python scripts/run_tutor_demo.py --provider dashscope --generate-report
.venv/bin/python scripts/run_tutor_demo.py --offline --mcp
.venv/bin/pytest
.venv/bin/ruff check .
```

The default four turns demonstrate colloquial query rewriting, Redis-backed
follow-ups, expression polishing and an evidence-based refusal. Offline mode
ignores `.env`, uses local retrieval and in-process fakeredis, and makes no network
requests or storage directories. `--message` may be repeated for custom lessons.
Live mode reads the normal settings and supports DashScope, DeepSeek and vLLM;
configured providers receive lesson content and may charge for requests.

`ALIX_REDIS_URL=fakeredis://` is the default. Use `redis://localhost:6379/0` for
cross-process sessions, with `ALIX_SESSION_TTL_SECONDS=604800` (seven days).
fakeredis retains state only for the lifetime of its client/process. Both modes
store learner profiles and the most recent 40 chat messages while preserving all
session citation labels. The same learner/session IDs resume live Redis sessions;
CLI CEFR and weak-tag defaults apply only when creating a profile.

The compiled `StateGraph` rewrites weak recall at most once, verifies evidence,
then generates or refuses before persisting. Weak grammar tags boost retrieval
without excluding other topics. Three CEFR pedagogy templates control explanation
style independently of retrieval widening for advanced grammar questions.

All three tools share Pydantic validation, OpenAI Function Calling schemas, up to
three transient attempts, a total eight-second execution budget, and deterministic
fallbacks. The MCP factory imports the official SDK's `FastMCP`; installed SDK v2
renamed it to `MCPServer`, which is supported through an official-class alias.
See the [Phase 2 tutor guide](projects/tutor_agent/README.md#phase-2-conversation-engine)
for the graph, Python APIs, MCP wiring and execution limits.

## Shared runtime

```python
from alix_common import get_settings
from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import request_context, setup_logging

settings = get_settings()
settings.ensure_storage_ready()
setup_logging(settings.alix_log_level, settings.alix_log_json)
router = LLMClientRouter(settings)
try:
    with request_context():
        reply = router.chat_completion(LLMProvider.VLLM, [{"role": "user", "content": "Hello!"}])
        print(reply)
finally:
    router.close()
```

Sync and async SDK clients accept injected HTTP transports or client factories.
The synchronous chat helper retries timeout, connection, rate-limit, and server
errors up to three total attempts with exponential backoff. Authentication and
bad-request errors fail immediately. SDK retries are disabled. The timer covers the
whole call, including retries; request IDs follow context across asynchronous tasks.
Call `close()` for sync clients and `await aclose()` for async clients after use;
closing an SDK client also closes an injected HTTP client.

## Projects and specification

- [Speaking tutor](projects/tutor_agent/README.md)
- [Feedback fine-tuning](projects/feedback_finetune/README.md)
- [Phase 0 contract](specs/phase0_foundation.md)
- [Phase 1 contract](specs/phase1_knowledge_and_retrieval.md)
- [Phase 2 contract](specs/phase2_agent_graph_and_mcp.md)
- [Implementation progress](PROGRESS.md)
