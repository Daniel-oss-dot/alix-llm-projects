# Implementation progress

## Phase 0 — monorepo foundation

- [x] Portable packaging, dependency groups, environment template, and Git ignores.
- [x] Settings with guarded external storage setup and Hugging Face cache handling.
- [x] Request context, JSON/text logging, and success/failure stage timers.
- [x] DashScope, DeepSeek, and vLLM routing with injectable clients and bounded retries.
- [x] Environment CLI with masked credentials and optional provider pings.
- [x] Project namespaces, documentation stubs, and sample-data policy.
- [x] Deterministic unit tests for storage, logging, clients, retries, and CLI behavior.
- [x] Validation results recorded after execution.

### Validation — 2026-12-11

- `pytest`: 51 passed on Python 3.13.9, with no live provider calls.
- `ruff check .`: passed with zero lint errors.
- `python scripts/check_env.py`: passed with optional cloud credentials absent.
- `python3 -m py_compile`: all nine Python source/test files passed.
- Offline wheel build: passed; wheel includes `alix_common` and both `projects` namespaces.
- Personal-path scan: passed for all non-ignored repository files, including the specification.

All uv commands used an explicitly selected external cache directory. The first
dependency sync encountered a sandbox network restriction; the approved retry
successfully installed dependencies, allowing the full acceptance checks to run.
Provider HTTP behavior, retries, and CLI ping statuses were validated with mocks;
live cloud connectivity and Linux/GPU execution were not exercised.

## Phase 1 — knowledge and retrieval

- [x] Validated document/chunk/filter/provenance models with ordered CEFR ranks.
- [x] 46 original bilingual documents: 16 grammar, 14 scenarios, 16 exam items.
- [x] Heading-aware chunking, atomic teaching examples, breadcrumbs and stable IDs.
- [x] Bilingual lexical tokens and normalized local/HTTP/lazy Hugging Face embeddings.
- [x] Local NumPy and BM25 persistence; injectable Milvus and Elasticsearch adapters.
- [x] Weighted RRF, learner metadata constraints, weak-tag boosts and reranking.
- [x] DashScope bounded retry/fallback and optional lazy BGE reranking.
- [x] Ingestion/query CLI, source export, fixed 20-query evaluation and documentation.
- [x] Deterministic offline tests including HTTP mocks and subprocess environment isolation.

### Validation — 2026-12-12

- `.venv/bin/pytest`: 92 passed (Phase 0 and Phase 1).
- `.venv/bin/ruff check .`: zero errors.
- CLI local embedding + lexical reranking: 46 documents, 184 chunks,
  **Recall@5 = 1.000** across 20 fixed bilingual questions, including multi-document
  relevance sets. The target is 0.85; this is a seed development benchmark.
- No dependency installation/sync was performed; existing virtualenv tools were used.
- Milvus/Elasticsearch and provider HTTP requests were validated with mocks.
  Live daemons, cloud models and optional Hugging Face downloads were not exercised.
- The retired `gte-rerank` contract default is preserved with a configurable model
  override; current provider availability must be checked for live use.

## Phase 2 — conversation graph, learner memory and MCP

- [x] Redis URL/session TTL settings, with in-process fakeredis defaults.
- [x] Validated learner profiles, chat/session records and structured lesson reports.
- [x] CEFR-tiered pedagogy, soft grammar boosts and resilient report generation.
- [x] Redis JSON round-trips, TTL refresh, session ownership checks and 40-message windows.
- [x] Pydantic tool inputs, OpenAI Function Calling schemas and deterministic diagnostics.
- [x] Three-attempt tool retries, a total timeout budget and independent local fallbacks.
- [x] Official MCP server exposing all three tools through the shared executor.
- [x] Compiled LangGraph nodes for context, tools, retrieval, one rewrite, evidence
  verification, refusal/generation, citation checking and persistence.
- [x] Advanced-topic retrieval headroom without changing beginner explanation style.
- [x] Multi-turn offline/live CLI, optional MCP stdio serving and post-lesson reports.
- [x] README graph/API/CLI documentation and deterministic Phase 2 acceptance tests.
- [x] Suite-wide temporary working directories and clean runtime environments;
  subprocesses stay isolated from the ignored root `.env`.

### Validation — 2026-12-12

- `.venv/bin/pytest`: **161 passed**, including all original **92** Phase 0/1 tests
  and **69** Phase 2 cases.
- `.venv/bin/ruff check .`: zero errors.
- `.venv/bin/python scripts/run_tutor_demo.py --offline --generate-report`: exit 0;
  first-turn rewrite, Redis follow-up, corrected expression, refusal with no citations,
  and a report with targeted practice items.
- Official MCP registration and `call_tool` exercise all three tools; retry/fallback
  also runs through the MCP boundary. The existing virtualenv contains SDK **2.3.0**:
  its official `MCPServer` rename is supported alongside the requested SDK v1
  `FastMCP` import. No dependencies were installed or synchronized.
- HTTP mocks confirm three provider requests on persistent tool failure, without
  nested router retries; the router's ordinary default remains three attempts.
- Personal-path audit covers tracked and new non-ignored files; only generic mount
  placeholders and synthetic mount-test paths are present.
- Real Redis, live LLM providers and MCP host transport integration were not exercised.
  Timed-out Python workers cannot be killed; in-flight I/O ends at its transport
  timeout. Same-session concurrent writes require caller serialization.

## Later phases

The SSE API, training and serving benchmarks remain unimplemented.
