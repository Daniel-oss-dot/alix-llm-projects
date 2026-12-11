# Alix English Speaking AI Tutor

Status: project namespace and shared runtime available; application work is planned.

Planned components:

- LangGraph conversation orchestration and learner profiles.
- Hybrid retrieval for English-learning knowledge and exercises.
- MCP tool integration and a FastAPI streaming SSE interface.

Use `alix_common` for settings, storage, request tracing, stage logs, and provider
routing. Store retrieval data in the configured `datasets` and `milvus` directories,
and outputs in `artifacts`. No tutor endpoint or learner data is included in Phase 0.
See the [root setup guide](../../README.md) for development and validation commands.
