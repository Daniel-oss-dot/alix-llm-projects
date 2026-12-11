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

## Later phases

The tutor graph, retrieval, learner profiles, MCP integration, SSE API, training,
evaluation, and serving benchmarks are not implemented in Phase 0.
