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

## Phase 3 — HTTP/SSE, evaluation and delivery

- [x] FastAPI factories, validated chat/profile/report schemas, health and OpenAPI.
- [x] Pure ASGI request context through the final stream body, request IDs, canary metadata and latency logs.
- [x] Real SSE meta/retrieval/delta/done frames; AsyncOpenAI token streaming and grounded fallbacks.
- [x] Shared citation whitelist, split-token citation sanitation and post-verification persistence.
- [x] Exactly 300 deterministic, distinct authored queries: 150/60/45/45 across four categories.
- [x] All 46 source documents covered; 30 near-domain negatives and two-source synthesis.
- [x] 20-item stratified preview, full JSONL exporter, rule metrics and category breakdowns.
- [x] Offline rubric and DeepSeek JSON judge with validated scores and explicit fallback provenance.
- [x] Thirty fixed seed calibration response snapshots, six intentional negatives, agreement calculation.
- [ ] Independent human review of the 30 seed labels (not performed or claimed).
- [x] Four-stage Bad Case attribution, all-query JSON and diagnostic Markdown reports.
- [x] CLI local baseline and separate stratified live generation/judge subset.
- [x] Non-root Python 3.12 Dockerfile, default API/Redis stack, optional full-search dependencies.
- [x] Chinese/English portfolio guide with architecture, graph and attribution Mermaid diagrams.
- [x] API/SSE, mocked online failures, dataset/judge/attribution, CLI and container contract tests.

### Validation — 2026-12-12

- Existing **182** Phase 0–2 tests remain passing. Phase 3 adds **68** cases; **250 passed** across the full suite.
- `.venv/bin/ruff check .`: **All checks passed**.
- Full 300-item offline baseline: **Recall@5 0.9229**, **citation_accuracy 0.9776**
  (223 non-refused knowledge answers), **unanswerable_refusal_rate 1.0000**,
  **conflict_both_sides_rate 0.7111**. Evaluation loop approximately **1.5 s**.
- Seed calibration agreement **1.0000** over 30 fixed response snapshots; 24 positive,
  6 intentionally corrupted negatives. These are authored seed labels pending independent
  human review, not completed human annotation evidence.
- 47 failures attributed: retrieval_miss 30, refusal_boundary 11, generation_or_citation 6.
  No source/chunk diagnostic evidence justified chunking attribution on this corpus;
  synthetic fixtures separately exercise that branch.
- HTTP and stream failures tested with injected mocks; tests run outside the checkout,
  strip runtime credentials and never consume root `.env`. Offline CLI ignores `.env`.
- No dependency installation, `uv sync` or `uv add` was performed. The existing user
  changes to dependency metadata and lockfile are preserved.
- Review correction: removed evaluation-specific nouns from `is_out_of_domain`.
  Generic exam/country labels are not evidence; the evidence gate checks the original
  standalone question against source text, with matching citation filtering. Rewrites
  cannot manufacture support. The 60 unsupported refusals split into 25 broad-domain
  and 35 insufficient-evidence decisions; 17 knowledge-backed queries are also refused.
- Auxiliary/CEFR regression: `have`/`has`/`had` are stopwords while `been`/`gone`
  remain meaningful. Two-term queries require both terms; retrieval widening checks
  original-intent support after rewriting. The A2 SSE regression verifies B2 headroom,
  present-perfect citations, exclusion of incidental medical/bank examples and A2 pedagogy.
- Removed manual-run `storage/` artifacts. Follow-up CLI verification writes outside the
  repository; tests retain their temporary-directory and root `.env` isolation.
- Development-set benchmark only: retrieval concepts and refusal boundaries were tuned
  on the bundled corpus. Real-user generalisation and learned embedding performance
  are not established by these scores.
- Docker CLI/daemon is unavailable here. Compose/Dockerfile are validated statically;
  image build, full-search daemons, Linux runtime and live LLMs were not exercised.

## Phase 4 — feedback data engineering

- [x] Validated SFT, DPO, evaluation and funnel schemas for three bilingual tasks.
- [x] CEFR-aware five-slot rubric and compact ChatML instructions.
- [x] CoEdIT and scored IELTS streaming, secondary essay adapter, and 24 authored grammar categories.
- [x] Grounded token-diff feedback, deterministic fixtures, and optional validated LLM refinement.
- [x] Exact and near-duplicate cleaning, stratified 9:1 splits, and held-out leakage audit.
- [x] Split-local DPO hard negatives for tone, difficulty, and rubric drift.
- [x] Offline/HF CLI, JSONL exports, JSON/Markdown reports, and synthetic 15/9-row Git previews.

### Validation — 2026-12-12

- `.venv/bin/pytest`: **273 passed**, including all **250** existing tests and **23** Phase 4 cases.
- `.venv/bin/ruff check .`: zero errors.
- Default offline CLI produced 4,500/500 SFT, 1,080/120 DPO, and 100 evaluation rows
  from 8,349 raw candidates. Holdout has 34 essay, 33 spoken, and 33 grammar items.
- The rare-shingle index processed all 8,349 fixture texts in about 2.1 seconds.
- All SFT responses, chosen DPO completions, and evaluation references passed the format
  validator. Held-out exact overlap was zero and maximum Jaccard was 0.6496.
- The acceptance suite mocks HF iterators and the distillation provider. Offline CLI
  tests run in temporary directories isolated from root `.env`. No dependencies were
  installed or synchronized. Live corpus ingestion and refinement remain unverified.

## Phase 5 — supervised training, DPO, and export

- [x] Validated Qwen2.5 SFT and DPO YAMLs, plus a six-run SFT ablation matrix.
- [x] Completion-only conversational SFT with LoRA and Linux CUDA NF4 QLoRA.
- [x] Automatic precision selection and environment-gated W&B tracking.
- [x] DPO with either a merged SFT reference or a frozen PEFT reference adapter.
- [x] SFT loss and perplexity, trainable parameter counts, and DPO reward metrics.
- [x] Single and batch generation, adapter lineage, and standalone model export.
- [x] SFT, DPO, and merge CLIs with offline smoke runs and sweep planning.
- [x] Real CPU tests for masking, frozen SFT references, policy updates, and export.

### Validation — 2026-12-13

- `.venv/bin/pytest`: **282 passed**, including all **273** existing tests and
  **9** Phase 5 cases. The real CPU test trains SFT and both DPO strategies,
  compares reference logits and weights, then exports and generates from both
  policies. It runs with network connections blocked.
- `.venv/bin/ruff check .`: zero errors.
- Offline CPU CLI timings were **3.74 s** for SFT, **5.27 s** for DPO with
  `merge_sft`, and **5.31 s** for DPO with `peft_ref_adapter`. CLI regression tests
  run outside the checkout and isolate the root `.env`. The repository path audit
  found only generic examples and synthetic paths.
- CUDA quantization settings were exercised with mocks. Full 7B training,
  live W&B logging, and vLLM serving await hardware or service validation.

## Phase 6 — held-out evaluation and serving benchmark

- [x] Base/SFT/DPO prediction generation and audited sample coverage with format comparisons.
- [x] Randomized A/B review pack, private assignment key, and offline HTML vote workbench.
- [x] Position-swapped DeepSeek judge and blinded vote scoring with 95% Wilson intervals.
- [x] Native HF and OpenAI SSE streaming benchmarks with explicit warmup exclusion.
- [x] W8A8 training-chat calibration and managed vLLM full-precision/INT8 serving with matched-load
  latency, throughput, SLA and format retention comparisons.
- [x] Evaluation and benchmark CLIs, execution guide, and Colab A100/L4 runner.
- [x] Offline regression tests for both CLIs, evaluation, serving metrics, and notebook code cells.

### Validation — 2026-12-13

- `.venv/bin/pytest` passed all **307** tests, including the **282** Phase 0–5
  tests and **25** Phase 6 cases. Both CLI subprocesses run outside the repository
  and use offline data or mocked HTTP.
- `.venv/bin/ruff check .` reported zero errors. The existing virtualenv was used
  directly.
- Both public review files passed the model-label leak check. The review
  JavaScript also passed a keyboard voting, autosave, reload, and export smoke test.
- The notebook passed the official NBFormat 4.5 schema check. All eight code
  cells and both embedded Python subprocess commands passed AST parsing.
  The results archive and GPU release guard were exercised with a mocked Colab
  runtime. The repository source audit found no personal machine paths.
- Full-size model results, live DeepSeek judgments, and GPU performance
  measurements are pending Phase 7.

## Phase 7 — live GPU results

- [x] Execute the Colab notebook (L4 training, A100 evaluation and serving) and archive results.
- [x] Position-swapped DeepSeek judge over the 100 blinded DPO/SFT pairs.
- [ ] Independent human preference review of the blinded pack.
- [ ] Rebuild DPO with on-policy hard negatives (see RESULTS.md).

### Validation — 2026-12-14

- Three SFT runs and one DPO run completed; the results bundle passed manifest
  and gzip CRC verification. Eval loss: anchor 0.0261, low LR 0.0345, rank 8 0.0277.
- Held-out format pass rate: Base 0%, SFT 99%, DPO 97%.
- vLLM on A100: BF16 2.95x HF at concurrency 1; W8A8 INT8 1.41x over BF16 at every
  level, 1–3 point format drop, all runs under the 3 s P95 SLA.
- Judge: DPO 5, SFT 5, ties 90 (Wilson 95% CI 23.7%–76.3%). 82 of 100 DPO outputs
  are identical to SFT; rule-generated rejections were too easy (reward accuracy 1.0
  from the first logs), so this DPO stage is a negative result.
- Colab issues fixed along the way: Transformers 4/5 argument compatibility,
  streamed subprocess logs, Drive FUSE corruption of the HF cache (moved to local
  NVMe), and resumable runs through a fixed `RUN_ID`.
- Details: [RESULTS.md](projects/feedback_finetune/RESULTS.md).
