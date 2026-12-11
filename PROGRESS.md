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

## Later phases

The tutor graph, learner-profile service, MCP integration, SSE API, training and
serving benchmarks remain unimplemented.
