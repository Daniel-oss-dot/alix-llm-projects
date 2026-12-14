# Alix LLM Projects

Python monorepo for an English speaking tutor and a learning-feedback fine-tuning
pipeline. Phase 0 supplies shared settings, safe storage initialization, request
tracing, stage timing, and OpenAI-compatible LLM routing. Phase 1 adds a bilingual
teaching corpus, structure-aware ingestion and hybrid dense/BM25 retrieval with
reranking. Phase 2 adds LangGraph conversations, adaptive learner profiles, Redis
session memory, resilient Function Calling tools, an official MCP server and lesson
reports. Phase 3 delivers FastAPI/SSE chat, a 300-item evaluation suite with judges
and Bad Case attribution, plus Docker deployment. Phase 4 adds a reproducible
feedback data pipeline for SFT, DPO, and held-out evaluation. Phase 5 adds
completion-only LoRA/QLoRA training, SFT-referenced DPO, and merged-model export.
Phase 6 adds held-out format scoring, blind preference review, serving benchmarks,
and the Colab A100/L4 runner for Phase 7.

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
pass. macOS external-volume paths always require that volume to exist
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

## API, evaluation and deployment (Phase 3)

```sh
.venv/bin/uvicorn projects.tutor_agent.api.app:create_default_app --factory --port 8000
# In another terminal:
curl -s http://localhost:8000/healthz
curl -N http://localhost:8000/v1/chat/stream \
  -H 'Content-Type: application/json' -H 'X-Canary-Track: canary' \
  -d '{"message":"现在完成时 have been to 和 have gone to 怎么区分？"}'
.venv/bin/python scripts/run_tutor_eval.py --offline
.venv/bin/pytest
.venv/bin/ruff check .

# Live stratified generation/judgment; requires provider credentials:
.venv/bin/python scripts/run_tutor_eval.py --chat-provider dashscope \
  --judge-provider deepseek --online-limit 20

# Default API + Redis stack; see tutor guide for storage directory ownership.
docker compose up --build -d
# Optional search infrastructure (MinIO environment credentials required):
docker compose --profile full-search up -d
```

The HTTP API includes profiles, synchronous chat, lesson reports and true SSE
`meta → retrieval → delta* → done`. Request IDs and stable/canary headers propagate
through the stream. Final citations use the same whitelist as synchronous answers;
failed provider streams append an explicit grounded fallback before persistence.

The 300 distinct authored queries cover answerable (150), unsupported (60, half
near-domain), multi-document (45), and contextual conflicts (45). The local
2026-12-12 benchmark measures **Recall@5 0.9229**, **citation accuracy 0.9776**,
**unsupported refusal 1.0000**, and **conflict both-sides 0.7111**, in about 1.5 s.
Evidence verification checks the original question against source content; generic
exam/country names and rewritten terms cannot establish support by themselves.
Of the 60 refusals, 25 use broad domain guards and 35 fail evidence verification.
There are also 17 refused knowledge-backed queries; this conservative local gate
still needs validation on unseen questions. These are development-set results.
The 30 calibration snapshots include six
intentional negatives; labels are authored seed labels **pending independent human
review**, not evidence of a completed human annotation study. Optional DeepSeek
judging preserves fallback provenance and reports online results separately.

Full JSONL and JSON/Markdown reports export under `settings.datasets_dir` and
`settings.artifacts_dir`. Only the [20-item preview](data/samples/eval_preview_20.jsonl)
is checked in. Offline evaluation ignores `.env`, uses in-memory retrieval/fakeredis
and does not create network clients. Docker configuration is contract-tested;
container execution and live provider benchmarks remain unverified here.
See the [complete tutor portfolio guide](projects/tutor_agent/README.md#phase-3-http-服务--fastapi-api)
for architecture/state Mermaid diagrams, API examples, scoring definitions and failure diagnosis.

## Feedback datasets (Phase 4)

```sh
.venv/bin/python scripts/build_feedback_dataset.py --source offline --storage-dir ./storage
.venv/bin/python scripts/build_feedback_dataset.py --source hf
```

The pipeline produces 4,500/500 SFT and 1,080/120 DPO train/validation rows plus
100 held-out evaluation prompts. Feedback covers essay review, spoken correction,
and grammar explanation with five bilingual sections and CEFR metadata. Offline
mode uses authored data and ignores `.env`. HF mode streams public corpora and
can refine a bounded set of SFT rows through DeepSeek or DashScope. The full run
exports under `datasets/feedback_finetune` in configured storage. See the
[feedback dataset guide](projects/feedback_finetune/README.md) for schema, corpus
provenance, leakage checks, and the Git previews.

## Feedback training and export (Phase 5)

```sh
.venv/bin/python scripts/run_sft_train.py --sweep --dry-run-plan
.venv/bin/python scripts/run_sft_train.py --tiny-smoke
.venv/bin/python scripts/run_dpo_train.py --tiny-smoke
```

The smoke commands run real PyTorch, PEFT, and TRL training on a local tiny Qwen2
checkpoint and Phase 4 synthetic examples. The production configs target
Qwen2.5-7B-Instruct. The project guide covers both DPO reference strategies, the
six-run ablation, and single or batched inference. [Training and export guide](projects/feedback_finetune/README.md#two-stage-training-phase-5)

## Feedback evaluation and serving (Phases 6–7)

```sh
.venv/bin/python scripts/run_feedback_eval.py run --help
.venv/bin/python scripts/run_vllm_benchmark.py --help
.venv/bin/pytest
.venv/bin/ruff check .
```

Evaluate Base, SFT, and DPO on the same held-out feedback prompts. The evaluation
exports format comparisons and an offline A/B workbench with vote downloads.
A position-swapped DeepSeek judge is optional. The serving benchmark compares
native HF, full-precision vLLM, and W8A8 INT8 at matched loads and measures
format retention alongside latency and throughput.
[Evaluation, benchmarking, and GPU instructions](projects/feedback_finetune/README.md#held-out-format-and-preference-evaluation-phase-6)

The [Phase 7 Colab notebook](notebooks/alix_phase7_colab_gpu_runner.ipynb) automates
the live GPU run, stores artifacts in Drive, and releases the runtime after
archive verification.

Measured Phase 7 results ([full report](projects/feedback_finetune/RESULTS.md)):

- Held-out format pass rate: Base 0%, SFT **99%**, DPO 97% (100 prompts).
- Serving on A100: vLLM BF16 is **2.95x** HF native throughput at one request;
  W8A8 INT8 adds **1.41x** over BF16 (1,915 output tok/s at 16 concurrent requests,
  P95 2.07 s), with a 1–3 point format pass-rate drop.
- DPO showed no measurable preference gain over SFT (5–5 with 90 ties); 82 of 100
  outputs were identical. The report explains the cause and the planned fix.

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
- [Phase 3 contract](specs/phase3_api_eval_and_delivery.md)
- [Phase 4 contract](specs/phase4_feedback_data_engineering.md)
- [Phase 5 contract](specs/phase5_sft_dpo_training.md)
- [Phase 6 contract](specs/phase6_eval_benchmark_and_colab.md)
- [Phase 7 GPU results](projects/feedback_finetune/RESULTS.md)
- [Implementation progress](PROGRESS.md)
