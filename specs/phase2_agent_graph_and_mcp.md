# Phase 2 Engineering Specification: LangGraph Orchestration, Learner Profile, Redis Persistence & Function Calling / MCP Tools

## 1. Objective
Implement the core **Agentic Conversation Engine** for **Project 1 (`projects/tutor_agent`)**, fulfilling every architectural requirement in the Alix AI Speaking Tutor design:
1. **LangGraph Stateful Orchestration (`StateGraph`)**:
   - Empty / low-score recall triggers **Query Rewrite** (colloquial phrasing -> canonical retrieval query + bilingual synonym expansion, bounded to `max_rewrites = 1` to prevent infinite loops).
   - **Evidence Sufficiency Verification & Refusal Fallback Node** (`verify_evidence` -> `refuse_answer` vs `generate_answer`) to suppress hallucination on out-of-domain or unsupported questions.
   - Multi-turn conversation history & citation provenance maintained in Graph `State` and persisted in **Redis** (`redis-py` with automatic `fakeredis` local mode when no external Redis server URL is configured).
2. **Learner Profile & Adaptive Explanation**:
   - `LearnerProfile` (CEFR level `A1..C2`, assessed `weak_grammar_tags`, practiced topics, recent mistakes) stored in Redis and consumed by **both** retrieval (`RetrievalFilter` difficulty cap + `boost_grammar_tags`) and generation (CEFR-tiered pedagogical prompt templates & example sentence complexity).
   - Post-lesson automatic generation of **`LessonReport`** (learning summary + targeted weak-point practice checklist).
3. **Function Calling & Official MCP Server**:
   - Strict Pydantic schemas & input validation for speaking tutor tools (`search_speaking_topics`, `polish_spoken_expression`, `generate_weakness_drills`).
   - OpenAI Function Calling tool definitions + bounded `tenacity` retry + hard timeout budget + **graceful degradation** on tool timeout/failure.
   - Official `mcp` SDK (`FastMCP`) server exposing the exact validated tools over MCP.

---

## 2. Files & Modules to Implement

```text
projects/
└── tutor_agent/
    ├── __init__.py
    ├── README.md                         # Updated with Phase 2 LangGraph diagram, MCP & CLI usage
    ├── profile/
    │   ├── __init__.py
    │   ├── models.py                     # LearnerProfile, ChatTurn, SessionStateRecord, LessonReport
    │   └── adaptive.py                   # build_adaptive_retrieval_filter, build_adaptive_system_prompt, generate_lesson_report
    ├── memory/
    │   ├── __init__.py
    │   └── redis_store.py                # create_redis_client (real redis:// or fakeredis) + RedisTutorStore (sessions + profiles + TTL)
    ├── tools/
    │   ├── __init__.py
    │   ├── schemas.py                    # TopicSearchInput, ExpressionPolishInput, WeaknessDrillInput, ToolExecutionResult
    │   ├── registry.py                   # TutorToolset + ToolExecutor (Pydantic validation, retry, timeout, graceful fallback, OpenAI tool schemas)
    │   └── mcp_server.py                 # FastMCP server wrapping TutorToolset tools
    └── graph/
        ├── __init__.py
        ├── state.py                      # TutorGraphState (TypedDict) & TutorTurnResponse (Pydantic)
        ├── nodes.py                      # Node implementations + offline/LLM-backed strategy support
        └── workflow.py                   # build_tutor_graph() compiling LangGraph StateGraph + TutorAgentService facade
scripts/
└── run_tutor_demo.py                     # CLI demo supporting multi-turn Q&A, query rewrite, refusal, tool calling, and --generate-report
tests/
└── test_phase2_agent_graph.py            # Deterministic unit & integration tests (zero live network required)
```

---

## 3. Detailed Component Contracts

### 3.1 Settings Additions (`src/alix_common/settings.py` & `.env.example`)
Add optional Redis configuration to `AlixSettings` and `.env.example` (preserving 100% backward compatibility with all Phase 0 & Phase 1 tests!):
- `alix_redis_url: str = "fakeredis://"` (when set to `redis://localhost:6379/0` or `redis://redis:6379/0`, uses `redis.Redis.from_url`; when `"fakeredis://"` or empty, uses `fakeredis.FakeRedis(decode_responses=True)`).
- `alix_session_ttl_seconds: int = 604800` (7 days default TTL).

### 3.2 Learner Profile & Session Models (`projects/tutor_agent/profile/models.py`)
- `ChatTurn(BaseModel)`:
  - `role: Literal["user", "assistant"]`
  - `content: str`
  - `citations: list[str] = Field(default_factory=list)`
  - `rewritten_query: str | None = None`
  - `refused: bool = False`
  - `tool_calls: list[str] = Field(default_factory=list)`
- `LearnerProfile(BaseModel)`:
  - `learner_id: str = Field(min_length=1)`
  - `cefr_level: CEFRLevel = CEFRLevel.B1`
  - `weak_grammar_tags: list[str] = Field(default_factory=list)`
  - `target_exam: str = "IELTS Speaking"`
  - `practiced_topics: list[str] = Field(default_factory=list)`
  - `recent_mistakes: list[str] = Field(default_factory=list)`
- `SessionStateRecord(BaseModel)`:
  - `session_id: str = Field(min_length=1)`
  - `learner_id: str = Field(min_length=1)`
  - `turns: list[ChatTurn] = Field(default_factory=list)`
  - `citations_history: list[str] = Field(default_factory=list)`
  - `active_topic: str = ""`
- `LessonReport(BaseModel)`:
  - `session_id: str`
  - `learner_id: str`
  - `cefr_level: CEFRLevel`
  - `turn_count: int`
  - `covered_citations: list[str]`
  - `focus_weak_tags: list[str]`
  - `summary_markdown: str`
  - `practice_checklist: list[str]` (at least 3 actionable practice items matching the learner's CEFR level and weak tags)

### 3.3 Adaptive Pedagogy (`projects/tutor_agent/profile/adaptive.py`)
- `build_adaptive_retrieval_filter(profile: LearnerProfile, source_types: list[SourceType] | None = None, level_headroom: int = 0) -> RetrievalFilter`:
  - Computes `target_rank = min(6, max(1, cefr_to_rank(profile.cefr_level) + level_headroom))` and maps back to `CEFRLevel`.
  - Sets `max_cefr_level` to that target level, `source_types=source_types`, and `boost_grammar_tags=list(profile.weak_grammar_tags)` (do NOT set hard `grammar_tags` allow-list here, because learners can ask about any topic while still boosting their weak grammar points!).
- `build_adaptive_system_prompt(profile: LearnerProfile) -> str`:
  - Explicitly branches into **3 distinct pedagogical templates** based on `profile.cefr_level`:
    1. `A1` / `A2` (`[FOUNDATION TEMPLATE]`): Plain Chinese step-by-step explanation, simple short English examples (`<= 10` words), basic vocabulary, warm encouragement.
    2. `B1` / `B2` (`[INTERMEDIATE TEMPLATE]`): Bilingual rule explanation + spoken contrast examples (`10-18` words), explicitly warns against common mistakes in `profile.weak_grammar_tags`.
    3. `C1` / `C2` (`[ADVANCED TEMPLATE]`): Nuanced register/pragmatics analysis, natural idiomatic collocations & Band 7.5+ sentence structures, concise precision notes.
  - All templates MUST instruct the model to cite supporting evidence inline as `[citation_label]` (using ONLY provided evidence labels) and explicitly distinguish applicable contexts whenever multiple sources show register or regional differences.
- `generate_lesson_report(session: SessionStateRecord, profile: LearnerProfile, router: LLMClientRouter | None = None, provider: LLMProvider = LLMProvider.DASHSCOPE) -> LessonReport`:
  - Uses conversation turns + `citations_history` + `profile.weak_grammar_tags` to build a structured `LessonReport`.
  - When `router` is provided and configured, prompts the LLM for JSON `{summary_markdown, practice_checklist, focus_weak_tags}` and validates it; if offline, unconfigured, or malformed/failing, falls back cleanly to a deterministic pedagogical report builder so post-lesson report generation never fails.

### 3.4 Redis Session & Profile Store (`projects/tutor_agent/memory/redis_store.py`)
- `create_redis_client(redis_url: str = "fakeredis://")` -> returns `fakeredis.FakeRedis(decode_responses=True)` when `redis_url` starts with `"fakeredis"` or is empty, else `redis.Redis.from_url(redis_url, decode_responses=True)`.
- `RedisTutorStore`:
  - Keys: `alix:session:{session_id}` (written via `setex(key, self.ttl_seconds, json_str)`) and `alix:profile:{learner_id}` (`setex` or `set`).
  - Methods: `get_or_create_profile(learner_id, default_cefr=CEFRLevel.B1, weak_grammar_tags=None)`, `save_profile(profile)`, `get_or_create_session(session_id, learner_id)`, `save_session(session)` (truncating stored `turns` safely to `max_turns=40` while preserving recent context), `delete_session(session_id)`.

### 3.5 Function Calling, Tool Executor & MCP Server (`projects/tutor_agent/tools/`)
- **Schemas (`schemas.py`)**:
  - `TopicSearchInput`: `topic_keyword: str` (stripped, non-empty, `<= 120` chars), `cefr_level: CEFRLevel = CEFRLevel.B1`, `category: Literal["exam", "scenario", "any"] = "any"`, `top_k: int` (`1..8`, default `3`).
  - `ExpressionPolishInput`: `learner_sentence: str` (stripped, `2..500` chars), `target_cefr: CEFRLevel = CEFRLevel.B2`, `register_style: Literal["casual_spoken", "ielts_speaking", "business_polite"] = "ielts_speaking"`.
  - `WeaknessDrillInput`: `grammar_tag: str` (stripped, `1..64` chars, pattern `^[a-z0-9_ -]+$`), `cefr_level: CEFRLevel = CEFRLevel.B1`, `count: int` (`1..5`, default `3`).
  - `ToolExecutionResult(BaseModel)`: `tool_name: str`, `ok: bool`, `degraded: bool = False`, `error_code: str | None = None`, `data: dict[str, Any]`, `citations: list[str] = Field(default_factory=list)`.
- **`TutorToolset` & `ToolExecutor` (`registry.py`)**:
  - Implements the 3 tools:
    1. `search_speaking_topics`: Searches `HybridRetrievalPipeline` filtered to `SPEAKING_EXAM_BANK` / `SCENARIO_DIALOGUE` and `max_cefr_level = input.cefr_level`.
    2. `polish_spoken_expression`: Polishes `learner_sentence` to `target_cefr` & `register_style` using `LLMClientRouter` when configured (with strict JSON response parsing), and has a deterministic rule+retrieval diagnostic fallback (detecting common learner errors like `"have went"`, `"informations"`, `"advices"`, `"more better"`, `"discuss about"`, `"married with"`, `"look forward to see"`, tense/agreement slips, or offering register framing) when offline or degraded!
    3. `generate_weakness_drills`: Queries `GRAMMAR_GUIDE` chunks matching `grammar_tag` (with `max_cefr_level`) and builds `count` structured practice prompts + reference patterns.
  - `ToolExecutor`:
    - `openai_tool_schemas() -> list[dict[str, Any]]`: Exports clean OpenAI Function Calling JSON schemas derived from the Pydantic input models.
    - `execute(tool_name: str, raw_arguments: str | dict[str, Any]) -> ToolExecutionResult`:
      1. Parses JSON & validates with Pydantic; on `ValidationError` or `JSONDecodeError` or unknown tool name, returns `ToolExecutionResult(ok=False, degraded=False, error_code="ValidationError" / "UnknownToolError", ...)` immediately **without retrying**!
      2. Executes inside a bounded timeout (`timeout_seconds: float = 8.0`, using `concurrent.futures.ThreadPoolExecutor` timeout or equivalent) + `tenacity` retry (`stop_after_attempt(3)` on transient `TimeoutError`, `APITimeoutError`, `APIConnectionError`, `RateLimitError`, `InternalServerError`, `httpx.HTTPError`).
      3. **Timeout / Failure Degradation**: If retries exhaust or timeout fires, logs warning via `track_stage` / logger and invokes the tool's deterministic fallback returning `ToolExecutionResult(ok=True, degraded=True, error_code=type(exc).__name__, ...)` so downstream generation continues smoothly!
- **MCP Server (`mcp_server.py`)**:
  - `create_tutor_mcp_server(tool_executor: ToolExecutor) -> FastMCP`:
    - Registers `search_speaking_topics`, `polish_spoken_expression`, and `generate_weakness_drills` on an official `mcp.server.fastmcp.FastMCP` instance, delegating execution through `tool_executor.execute(...)` so input validation, retry, and timeout degradation apply uniformly to MCP callers too!

### 3.6 LangGraph Workflow (`projects/tutor_agent/graph/`)
- **`TutorGraphState` (`state.py`)**:
  - Includes `request_id`, `session_id`, `learner_id`, `user_message`, `standalone_query`, `active_query`, `rewrite_count`, `rewritten_query`, `profile`, `history_turns`, `tool_results`, `retrieved_candidates`, `recall_empty_or_weak`, `evidence_sufficient`, `evidence_reason`, `refused`, `answer`, `citations`, `stage_timings_ms`.
- **Explicit Graph Nodes (`nodes.py` & `workflow.py`)**:
  1. `load_context`: Loads `LearnerProfile` and `SessionStateRecord` from `RedisTutorStore`; resolves conversational follow-ups (e.g., if `user_message` is short/anaphoric like `"那 since 和 for 呢？"` or `"再举个商务场景的例子"` and `session.active_topic` / last turn exists, builds contextualized `standalone_query` combining the prior topic anchor with the current question!).
  2. `plan_and_run_tools`:
     - Determines if a tool should be called:
       - Online mode (when `router` is configured and `enable_llm_tool_calling=True`): sends `openai_tool_schemas()` to LLM (`tool_choice="auto"`) or honors deterministic high-confidence tool triggers (e.g., explicit expression correction request `"帮我润色/纠错这句话: ..."` -> `polish_spoken_expression`; explicit drill request `"给我出几道...专项练习"` -> `generate_weakness_drills`; explicit speaking topic lookup `"帮我找几个关于...的雅思口语话题"` -> `search_speaking_topics`).
       - Executes selected tool(s) through `ToolExecutor.execute(...)` and records `tool_results`.
  3. `retrieve`:
     - Runs `HybridRetrievalPipeline.retrieve(state["active_query"], top_k=5, filters=adaptive_filter)`.
     - **Important**: When `max_cefr_level` filtered out ALL higher-level chunks for an advanced grammar topic (e.g., an `A2` learner explicitly asks `"Not only 倒装句怎么用"` which is tagged `C1`), check if unfiltered recall finds a strong hit OR allow `rewrite_query` / broader CEFR fallback note! Specifically: in `retrieve`, apply `build_adaptive_retrieval_filter(profile)` first; if 0 candidates or very weak score AND `rewrite_count > 0`, allow widening `level_headroom=2` on the retry pass while keeping the `A1/A2` simplified generation template so a beginner asking about an advanced grammar term still gets an easy-to-understand answer instead of a false refusal! (Document this thoughtful pedagogical design!)
  4. Conditional routing `should_rewrite_query(state)`:
     - Checks if retrieval is empty or weak (`not candidates` or `max_score < min_recall_score` or zero lexical token overlap with non-stopword query terms).
     - If weak AND `state["rewrite_count"] < 1`: routes to `"rewrite_query"`.
     - Otherwise: routes to `"verify_evidence"`.
  5. `rewrite_query`:
     - Increments `rewrite_count += 1`.
     - Rewrites colloquial / colloquial-Chinese / slangy query into a clean retrieval query + appends bilingual domain synonyms (using a rich built-in colloquial-to-canonical bilingual synonym map, e.g. `"去过和去了没回"` -> `"have been to have gone to 现在完成时 present perfect"`, `"假设过去没做后悔"` -> `"wish had done third conditional 虚拟语气"`, `"飞机晚点没赶上下一班"` -> `"missed connection flight delay rebooking airport"`, `"定语从句加不加逗号"` -> `"non-defining relative clauses which that 非限定性定语从句"`, PLUS optional LLM query expansion when online!).
     - Loops back to `"retrieve"`.
  6. `verify_evidence`:
     - Checks:
       a) Explicit out-of-domain / unsafe / non-English-learning topics (e.g., stock investment picks, cooking recipes, weather forecasts, medical prescriptions, Python/Java coding homework, math calculus, politics) -> `evidence_sufficient = False, evidence_reason = "out_of_domain"`.
       b) If a tool succeeded (`polish_spoken_expression` on a user-provided English sentence) -> `evidence_sufficient = True`.
       c) Otherwise checks retrieved evidence quality: requires non-empty `retrieved_candidates` whose top candidate meets `min_evidence_score` AND has meaningful content overlap with `active_query` (so random unrelated questions like `"量子计算机的超导比特温度是多少"` or `"怎么做红烧肉"` that happen to get tiny hash-vector cosine noise are cleanly rejected with `evidence_sufficient = False, evidence_reason = "insufficient_evidence"`!).
  7. Conditional routing `route_after_verification(state)`:
     - `"generate_answer"` if `state["evidence_sufficient"]` else `"refuse_answer"`.
  8. `refuse_answer`:
     - Sets `refused = True`, `citations = []`, and produces a polite, clear refusal message stating that the question is outside the verified English speaking & grammar knowledge base, guiding the learner back to grammar Q&A, scenario dialogues, or IELTS speaking practice.
  9. `generate_answer`:
     - Builds adaptive prompt via `build_adaptive_system_prompt(profile)` + formats retrieved evidence chunks with `[citation_label]` + any `tool_results` + recent `history_turns`.
     - Calls `LLMClientRouter` when configured (or a clean deterministic evidence-grounded synthesizer in `--offline` / unit-test mode that formats according to the exact CEFR tier template and cites `[citation_label]`).
     - **Citation Verification Post-Check**: Extracts `[doc_id#section]` citations from the generated answer, strips/flags any citation label NOT present in the actual retrieved evidence + tool citations, and ensures at least the top used evidence citation is attached accurately (`citations` list).
  10. `persist_state`:
      - Saves updated `SessionStateRecord` (new user & assistant `ChatTurn`s, deduplicated `citations_history`, updated `active_topic`) and updated `LearnerProfile` (`practiced_topics`) into `RedisTutorStore`!

### 3.7 CLI Demo (`scripts/run_tutor_demo.py`)
- Supports `--offline` (deterministic zero-network run) and live `--provider {dashscope,deepseek,vllm}` mode!
- Runs a scripted 4-turn multi-capability showcase (or custom `--message` / `--session-id` / `--cefr`):
  1. **Turn 1 (Colloquial Query -> Query Rewrite -> Adaptive Grounded Answer)**: e.g. `"我老分不清去过某地回来了和去了还没回来英语咋说"` for a `B1` learner with `weak_grammar_tags=["present_perfect"]`.
  2. **Turn 2 (Multi-turn Follow-up via Redis State)**: `"那 since 和 for 在这个时态里怎么搭配？"` (demonstrates Redis session history + citation tracking!).
  3. **Turn 3 (Tool Calling / Expression Polish)**: `"帮我润色这句口语：I very like discuss about AI informations with my classmates."`
  4. **Turn 4 (Out-of-Domain Refusal)**: `"顺便问一下明天A股新能源板块买哪只股票能涨停？"` (demonstrates `verify_evidence` -> `refuse_answer` with `refused=True` and `citations=[]`!).
  5. **Post-Lesson Report (`--generate-report`)**: Outputs `LessonReport` summary & 3+ targeted weak-point practice drills!

### 3.8 Unit Tests (`tests/test_phase2_agent_graph.py`)
Write thorough deterministic offline tests verifying:
1. `build_adaptive_retrieval_filter` and `build_adaptive_system_prompt` produce distinct A1/A2, B1/B2, and C1/C2 templates and weak-tag boosts.
2. `RedisTutorStore` round-trips `LearnerProfile` and `SessionStateRecord` with TTL (`redis.ttl(key) > 0`), preserves multi-turn `citations_history`, and enforces `max_turns` windowing.
3. `ToolExecutor`:
   - Pydantic input validation rejects blank `learner_sentence` or invalid `top_k` with `ok=False, degraded=False` and `0` retries.
   - Transient tool error retries and recovers; persistent timeout/failure degrades gracefully (`ok=True, degraded=True`) without crashing.
   - OpenAI Function Calling JSON schemas are valid.
4. `create_tutor_mcp_server`: Official `FastMCP` server registers all 3 tools and successfully executes tool calls through MCP (`mcp.call_tool(...)`).
5. **LangGraph StateGraph End-to-End Flows**:
   - **Query Rewrite trigger**: Colloquial/initially-empty recall triggers `rewrite_query` (`rewrite_count == 1`), recovers relevant chunks on second `retrieve`, and NEVER loops more than once even if recall stays empty!
   - **Evidence Sufficiency & Refusal**: Out-of-domain / unsupported query (`"怎么做正宗红烧肉"`, `"明天买哪只股票"`) routes to `refuse_answer` (`refused=True`, `citations == []`).
   - **Citation Integrity Guard**: If a mocked LLM hallucinates a fake citation `[fake_doc#fake_sec]`, post-verification strips the fake citation so only genuinely retrieved evidence labels appear in `response.citations`!
   - **Multi-turn Redis Continuity & Post-Lesson Report**: Turn 1 -> Turn 2 anaphoric follow-up resolves topic from Redis session state, and `generate_lesson_report` returns valid `LessonReport` with `>= 3` drills.
   - CLI `scripts/run_tutor_demo.py --offline --generate-report` runs in an isolated subprocess (`ALIX_REQUIRE_MOUNTED_VOLUME=false`) and exits `0`.

---

## 4. Acceptance Criteria
- `.venv/bin/pytest` passes 100% across Phase 0 + Phase 1 + Phase 2 tests.
- `.venv/bin/ruff check .` passes with 0 errors.
- `.venv/bin/python scripts/run_tutor_demo.py --offline --generate-report` exits `0`.
- Zero hardcoded personal paths (`/Volumes/...` or `/Users/...`) in any repository file.
