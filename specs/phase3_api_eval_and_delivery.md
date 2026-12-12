# Phase 3 Engineering Specification: FastAPI SSE Streaming Service, 300-Item 4-Category Evaluation & Containerized Delivery

## 1. Objective
Complete **Project 1 (`projects/tutor_agent`: Alix English Speaking AI Tutor)** to production-delivery quality by implementing:
1. **FastAPI Service & SSE Streaming (`/v1/chat`, `/v1/chat/stream`, `/v1/profiles/{learner_id}`, `/v1/sessions/{session_id}/report`, `/healthz`)**:
   - End-to-end `X-Request-ID` tracing middleware, canary release metadata (`X-Canary-Track`), structured request/latency logs, and real `text/event-stream` Server-Sent Events (`meta` -> `retrieval` -> token `delta`s -> post-verified `done`).
2. **300-Item 4-Category Evaluation Suite + Rule & `LLM-as-a-Judge` Scoring + Bad Case Root-Cause Attribution**:
   - Exact **300 structured test cases** covering **`answerable` (150)**, **`unanswerable` (60, including near-domain hard negatives)**, **`multi_doc` (45)**, and **`conflict` (45)**.
   - Rule-based verification (`Recall@5`, `citation_accuracy`, `unanswerable_refusal_rate`, `conflict_both_sides_rate`) + optional online **DeepSeek `LLM-as-a-Judge`** scoring (`--online-limit N`) + **30-item human gold label alignment (`judge_human_agreement_rate`)**.
   - Automated **Bad Case Attribution** mapping every failure to `chunking_granularity`, `retrieval_miss`, `refusal_boundary`, or `generation_or_citation`, exporting `tutor_eval_report.json` and `tutor_eval_report.md` to `settings.artifacts_dir`.
3. **Containerized Delivery & Documentation**:
   - Production `projects/tutor_agent/Dockerfile` and root `docker-compose.yml` (default `tutor-api` + `redis` stack, plus `full-search` profile with `elasticsearch` and `milvus` standalone).
   - Comprehensive `projects/tutor_agent/README.md` with Mermaid architecture & LangGraph state diagrams, API/SSE curl examples, evaluation benchmarks, and reproduction steps.

---

## 2. Files & Modules to Implement

```text
docker-compose.yml
data/
└── samples/
    └── eval_preview_20.jsonl             # 20-item stratified preview (5 per category) committed to Git
projects/
└── tutor_agent/
    ├── Dockerfile
    ├── README.md                         # Complete Project 1 documentation + Mermaid diagrams
    ├── api/
    │   ├── __init__.py
    │   ├── schemas.py                    # ChatRequest, ProfileUpdateRequest, ReportRequest, HealthResponse, StreamEvent payloads
    │   └── app.py                        # create_app() + create_default_app() + X-Request-ID middleware + SSE streaming generator
    └── eval/
        ├── __init__.py
        ├── models.py                     # EvalCategory, EvalSample, BadCaseStage, SampleEvalResult, EvalSummaryReport
        ├── dataset_builder.py            # Deterministic 300-item 4-category dataset builder + preview/storage exporters
        ├── judge.py                      # DeepSeek LLM-as-a-Judge + deterministic offline rubric judge + 30-item human alignment check
        └── evaluator.py                  # Full evaluation runner + Bad Case root-cause attribution + JSON/Markdown report writer
scripts/
└── run_tutor_eval.py                     # CLI evaluation runner (--offline or --provider dashscope --judge-provider deepseek --online-limit N)
tests/
└── test_phase3_api_and_eval.py           # FastAPI sync/SSE streaming tests, 300-item eval & attribution tests, Docker config contract tests
```

---

## 3. Detailed Technical Contracts

### 3.1 FastAPI Service & SSE Streaming (`projects/tutor_agent/api/`)
- **`ChatRequest(BaseModel)`**:
  - `message: str = Field(min_length=1, max_length=2000)`
  - `session_id: str = Field(default="default-session", min_length=1, max_length=128)`
  - `learner_id: str = Field(default="default-learner", min_length=1, max_length=128)`
  - `cefr_level: CEFRLevel | None = None` (if supplied, updates or initializes learner profile before turn)
  - `weak_grammar_tags: list[str] | None = None`
- **`ProfileUpdateRequest(BaseModel)`**:
  - `cefr_level: CEFRLevel`
  - `weak_grammar_tags: list[str] = Field(default_factory=list)`
  - `target_exam: str = "IELTS Speaking"`
- **Middleware**:
  - Reads incoming `X-Request-ID` (sanitized alphanumeric/dash `<= 64` chars) or generates a 12-char hex ID; wraps request execution in `request_context(req_id)`; attaches `X-Request-ID` and `X-Canary-Track` (default `"stable"`, or echoes validated `"canary"` when `X-Canary-Track: canary` is sent for gray-release routing verification!) to response headers; logs `http.request` stage completion with `elapsed_ms`.
- **Endpoints**:
  1. `GET /healthz`: Returns `200` JSON with `status="ok"`, `environment`, `indexed_chunks`, `redis_connected` (`bool(store.client.ping())`), `configured_providers` (`dashscope`, `deepseek`, `vllm`), and `canary_ready=True`.
  2. `GET /v1/profiles/{learner_id}` & `PUT /v1/profiles/{learner_id}`: Fetch or update `LearnerProfile` in `RedisTutorStore`.
  3. `POST /v1/chat`: Runs `TutorAgentService.chat(...)` (applying optional `cefr_level` / `weak_grammar_tags` profile update first) and returns `TutorTurnResponse`.
  4. `POST /v1/chat/stream`: Returns `StreamingResponse(..., media_type="text/event-stream")` with headers `Cache-Control: no-cache`, `X-Accel-Buffering: no`.
     - Emits well-formed SSE frames (`event: <name>\ndata: <single-line JSON>\n\n`):
       - `event: meta` -> `{"request_id": ..., "session_id": ..., "learner_id": ...}`
       - Executes pre-generation stages (`load_context` -> `plan_and_run_tools` -> `retrieve` -> conditional `rewrite_query` -> `retrieve` -> `verify_evidence`) and emits:
         `event: retrieval` -> `{"rewrite_count": ..., "rewritten_query": ..., "evidence_sufficient": ..., "evidence_reason": ..., "candidate_citations": [...]}`
       - Generation & Token Streaming:
         - If `not evidence_sufficient`: emits refusal text in `event: delta` chunks (`{"content": ...}`), runs `persist_state`, and emits `event: done` (`{"request_id": ..., "refused": true, "citations": [], "tool_calls": [...], "stage_timings_ms": ...}`).
         - If `evidence_sufficient`:
           - When online streaming is enabled and provider is configured, streams tokens from `AsyncOpenAI` (`stream=True`) yielding `event: delta` frames (`{"content": delta}`), accumulating the full text; if provider is offline/unconfigured or streaming errors mid-flight, falls back cleanly to chunked streaming of the grounded answer.
           - **Important Citation Integrity in Stream Mode**: After accumulating the full answer, runs the exact same citation whitelist verification as `generate_answer` (only citations present in verified retrieved chunks / tool results are returned in `done.citations`; if online output omitted inline citation tags despite having verified evidence, appends a final `event: delta` with `\n参考依据：[top_citation]` before `done`), persists the turn to `RedisTutorStore`, and emits `event: done` (`{"request_id": ..., "refused": false, "citations": [...], "tool_calls": [...], "stage_timings_ms": ...}`).
  5. `POST /v1/sessions/{session_id}/report`: Accepts `ReportRequest(learner_id: str)` and returns `LessonReport`.

### 3.2 300-Item 4-Category Evaluation Dataset (`projects/tutor_agent/eval/dataset_builder.py`)
- `build_eval_dataset() -> list[EvalSample]` MUST deterministically construct **exactly 300** distinct, realistic bilingual evaluation samples distributed across 4 categories:
  1. `EvalCategory.ANSWERABLE` (**150 samples**):
     - Derived systematically across all 46 corpus documents (16 grammar, 14 scenario, 16 speaking exam) using diverse, realistic learner phrasings (direct bilingual grammar queries, colloquial spoken queries needing rewrite, sentence-polishing requests, CEFR-specific usage questions, and scenario troubleshooting questions) — never mere copy-pastes of document titles.
  2. `EvalCategory.UNANSWERABLE` (**60 samples**):
     - **30 general out-of-domain queries**: A-share stocks, crypto, cooking recipes, weather forecasts, medical prescriptions, Python/Java/SQL coding problems, calculus/linear algebra, sports scores, movie box office.
     - **30 near-domain hard negatives** (crucial for realistic ~0.80–0.95 refusal evaluation rather than trivial 1.00 regex matching!): e.g., Japanese/French/German/Spanish grammar rules, Old English phonological history, GRE Quantitative / GMAT logic puzzles, US F-1 visa embassy fee receipts, specific university tuition/ranking numbers, phonetics IPA acoustic formant Hz measurements, legal contract translation notarization fees.
     - Ensure `nodes.py` (`is_out_of_domain` / `verify_evidence`) also handles near-domain unsupported languages/exams or low-evidence queries sensibly so `unanswerable_refusal_rate` lands naturally at **`>= 0.80`** (ideally `0.83–0.95`) without hurting `answerable` recall!
  3. `EvalCategory.MULTI_DOC` (**45 samples**):
     - Queries requiring evidence from **2 distinct `doc_id`s** (`len(expected_doc_ids) == 2`), covering AI tool cue card + AI education follow-up, personal waste reduction + government environmental policy, and practical cross-source synthesis (e.g., combining `grammar_present_perfect` / `grammar_conditionals` / `grammar_modals` / `grammar_polite` rules with `scenario_interview` / `scenario_deadline` / `scenario_hotel` / `scenario_airport` speaking scenarios!).
  4. `EvalCategory.CONFLICT` (**45 samples**):
     - Queries probing register or regional rule contrasts where two sources give context-dependent guidance (`exam_register_speaking` vs `exam_register_writing` on contractions; `exam_collective_british` vs `exam_collective_american` on collective noun verb agreement; `grammar_relative` vs formal restrictive editing; `grammar_wish` formal `were` vs casual spoken `was`).
- Include **30 human-annotated gold calibration records** (`human_gold_pass: bool | None` populated on 30 stratified items across the 4 categories, including several intentional hard/negative gold examples so human-judge alignment agreement can be computed meaningfully!).
- Commit `data/samples/eval_preview_20.jsonl` (5 per category = 20 samples) to Git, and provide `export_full_eval_dataset(datasets_dir) -> Path` writing all 300 items to `<datasets_dir>/tutor_eval_300.jsonl`.

### 3.3 Evaluator, DeepSeek Judge & Bad Case Attribution (`judge.py` & `evaluator.py`)
- **Rule Metrics (all 300 samples)**:
  - `recall_at_5`: Mean per-query document recall@5 (`|retrieved_top5_docs ∩ expected_doc_ids| / |expected_doc_ids|`) across the 240 answerable/multi_doc/conflict queries. Target: **`>= 0.85`**.
  - `citation_accuracy`: Across non-refused responses on the 240 knowledge-backed queries, fraction where `citations` is non-empty, every cited label belongs to retrieved/tool evidence (zero hallucinated citations), AND at least one citation's `doc_id` is in `expected_doc_ids`. Target: **`>= 0.90`**.
  - `unanswerable_refusal_rate`: Across the 60 `unanswerable` queries, fraction where `refused == True` and `citations == []`. Target: **`>= 0.80`**.
  - Category breakdown table (`answerable`, `unanswerable`, `multi_doc`, `conflict`) with per-category counts, `recall_at_5`, `citation_accuracy`, `refusal_rate`, and mean latency.
- **Judge (`TutorJudge` in `judge.py`)**:
  - `OfflineRubricJudge`: Deterministic rubric scorer checking evidence faithfulness, citation validity, refusal correctness, and conflict-context disambiguation.
  - `LLMJudge`: Uses `LLMClientRouter` (`default provider = LLMProvider.DEEPSEEK`, model `deepseek-chat`) to evaluate stratified online samples (`--online-limit N`), returning JSON `{faithfulness_score: 1..5, helpfulness_score: 1..5, overall_pass: bool, rationale: str}` parsed via `strip_json_fences()`, with graceful fallback to `OfflineRubricJudge` on network error.
  - Computes `judge_human_agreement_rate` on evaluated samples that carry `human_gold_pass is not None`.
- **Bad Case Root-Cause Attribution (`BadCaseStage` enum)**:
  - Any sample that fails (`recall_at_5 < 1.0`, wrong refusal decision, missing/wrong citation, or `judge_pass == False`) is attributed to a primary stage:
    - `CHUNKING_GRANULARITY = "chunking_granularity"`
    - `RETRIEVAL_MISS = "retrieval_miss"`
    - `REFUSAL_BOUNDARY = "refusal_boundary"`
    - `GENERATION_OR_CITATION = "generation_or_citation"`
  - Report includes bad-case counts by stage + up to 10 concrete representative Bad Cases with diagnostic remediation notes.

### 3.4 CLI Runner (`scripts/run_tutor_eval.py`)
- Flags:
  - `--offline`: Runs all 300 samples offline (`Recall@5`, `citation_accuracy`, `unanswerable_refusal_rate`, `judge_human_agreement_rate`, Bad Case attribution) in `< 5` seconds without touching `.env` or network.
  - `--online-limit N` (default `0`; when `> 0`, runs all 300 samples through local/hybrid retrieval & rule checks AND runs a stratified subset of `N` samples — e.g. `--online-limit 20` -> 5 per category, prioritizing `human_gold_pass` items! — end-to-end through live `--chat-provider dashscope` generation + `--judge-provider deepseek` `LLM-as-a-Judge`, recording both full-300 retrieval/refusal/citation metrics and live online LLM generation + DeepSeek Judge scores & human alignment rate!).
  - Exports `tutor_eval_300.jsonl` to `settings.datasets_dir` and `tutor_eval_report.json` + `tutor_eval_report.md` to `settings.artifacts_dir` (when `--output-dir` or mounted storage is used).

### 3.5 Containerization & Project 1 Documentation
- `projects/tutor_agent/Dockerfile`: Clean Python 3.12 slim image installing project with `uv`, non-root user, `EXPOSE 8000`, `HEALTHCHECK` hitting `/healthz`, running uvicorn factory `projects.tutor_agent.api.app:create_default_app`.
- `docker-compose.yml`:
  - Default services: `tutor-api` (port `8000:8000`, `ALIX_REDIS_URL=redis://redis:6379/0`, `.env` env_file, volume `./storage:/app/storage`) + `redis` (`redis:7-alpine` with healthcheck).
  - Optional profile `full-search`: `elasticsearch` (`8.15.0` single-node) + `milvus-etcd` + `milvus-minio` + `milvus-standalone` (`milvusdb/milvus:v2.4.13`).
- `projects/tutor_agent/README.md`: Comprehensive, portfolio-grade Chinese + English technical README with Mermaid architecture diagram, LangGraph node flowchart, FastAPI SSE protocol specification, 300-item evaluation methodology & Bad Case attribution guide, and Docker deployment commands.

### 3.6 Unit & Integration Tests (`tests/test_phase3_api_and_eval.py`)
1. **FastAPI & SSE Streaming Tests** (using `httpx.AsyncClient(transport=httpx.ASGITransport(app=app))` or `fastapi.testclient.TestClient`):
   - `/healthz` returns `200`, `X-Request-ID` header echo/generation, and `X-Canary-Track` header handling.
   - `PUT` and `GET /v1/profiles/{learner_id}` persist CEFR & weak tags in Redis and immediately influence `/v1/chat` explanation template (`FOUNDATION` vs `ADVANCED`).
   - `POST /v1/chat` multi-turn session continuity + out-of-domain refusal + `/v1/sessions/{session_id}/report`.
   - `POST /v1/chat/stream` SSE framing test: parses `event: meta`, `event: retrieval`, multiple `event: delta` chunks, and `event: done`, verifying streamed deltas reconstruct the answer, hallucinated citations in mocked online token streams are sanitized out of `done.citations`, and turns are persisted to Redis!
2. **300-Item Dataset & Evaluation Pipeline Tests**:
   - `build_eval_dataset()` produces **exact 300 unique items** (`150` answerable, `60` unanswerable, `45` multi_doc, `45` conflict) and `30` `human_gold_pass` annotations; `data/samples/eval_preview_20.jsonl` has 20 valid items.
   - Full 300-item offline evaluation achieves **`recall_at_5 >= 0.85`**, **`citation_accuracy >= 0.90`**, and **`unanswerable_refusal_rate >= 0.80`**.
   - `LLMJudge` parses fenced/plain DeepSeek JSON responses, computes `judge_human_agreement_rate`, and degrades gracefully on HTTP failure.
   - Bad Case attributor accurately distinguishes `retrieval_miss`, `refusal_boundary`, `chunking_granularity`, and `generation_or_citation` on synthetic failure fixtures.
3. **Container & CLI Contract Tests**:
   - Parse `docker-compose.yml` with `yaml.safe_load` verifying services (`tutor-api`, `redis`, `elasticsearch`, `milvus-standalone`), healthchecks, and absence of personal paths or hardcoded secrets; verify `projects/tutor_agent/Dockerfile` defines `HEALTHCHECK`, `EXPOSE 8000`, and `uvicorn` entrypoint.
   - Subprocess CLI `scripts/run_tutor_eval.py --offline` isolated from root `.env` exits `0`.

---

## 4. Acceptance Criteria
- `.venv/bin/pytest` passes 100% across all Phase 0 + Phase 1 + Phase 2 + Phase 3 tests.
- `.venv/bin/ruff check .` passes with 0 errors.
- `.venv/bin/python scripts/run_tutor_eval.py --offline` exits `0` with `Recall@5 >= 0.85`, `citation_accuracy >= 0.90`, `unanswerable_refusal_rate >= 0.80`.
- Zero personal machine paths (`/Volumes/...` or `/Users/...`) in any repository file.
