# Alix English Speaking AI Tutor

一个可复现的英语口语导师工程：双语知识检索、LangGraph 多轮教学、Redis 学习档案、
Function Calling/MCP 工具、FastAPI SSE 服务，以及 300 条四分类评测与失败归因。

**English:** An evidence-grounded speaking tutor with adaptive pedagogy, durable lesson
memory, real token streaming, reproducible evaluation and container delivery. Phases
0–3 are implemented; feedback fine-tuning remains a separate project.

| Engineering scope / 工程范围 | Delivered behavior |
|---|---|
| Knowledge | 46 original bilingual sources → 184 structure-aware chunks |
| Retrieval | Local hash vectors + BM25 → weighted RRF → lexical reranking; optional remote adapters |
| Agent | One rewrite maximum; evidence gate; three validated tools; CEFR-aware responses |
| Service | Sync chat, SSE chat, profile CRUD, lesson report, request tracing and canary metadata |
| Evaluation | 300 distinct queries, 30 fixed calibration snapshots, offline/DeepSeek judges, four failure stages |
| Deployment | Python 3.12 non-root image, Redis default stack, optional full-search infrastructure |

## 系统架构 / Architecture

```mermaid
flowchart LR
    Client[HTTP client / curl] --> API[FastAPI + request context]
    API --> Graph[LangGraph tutor stages]
    Graph <--> Redis[(Redis profiles + sessions)]
    Graph --> Tools[Validated Function Calling tools]
    MCP[MCP host] --> Tools
    Graph --> Search[Dense + BM25 + RRF + reranker]
    Corpus[46 bilingual sources] --> Chunker[Atomic structured chunking]
    Chunker --> Search
    Search --> Gate[Evidence verification]
    Tools --> Gate
    Gate --> Generator[Grounded local / provider answer]
    Generator --> Guard[Citation whitelist]
    Guard --> SSE[SSE delta + verified done]
    Samples[300 authored queries] --> Eval[Rule metrics + rubric / DeepSeek judge]
    Eval --> Graph
    Eval --> Reports[JSON + Markdown + Bad Cases]
```

默认 API 使用内存中的本地索引；Redis 可在进程间持久化档案与会话。云端生成仅在配置
相应 provider 时启用。`full-search` 启动搜索基础设施，接入现有 Milvus/Elasticsearch
adapter 仍需在 Python 中替换 pipeline，不能把启动容器视为 API 已切换后端。

## Run locally

Use the existing virtual environment from the repository root. These commands use
no network, model downloads, Milvus daemon or Elasticsearch daemon:

```sh
.venv/bin/python scripts/ingest_and_query_kb.py --offline --run-eval
.venv/bin/python scripts/ingest_and_query_kb.py --embedder local --reranker lexical \
  --query 'have been to 和 have gone to 有什么区别' \
  --max-cefr B1 --source-type grammar_guide
.venv/bin/pytest
.venv/bin/ruff check .
```

Set `ALIX_STORAGE_DIR` in your environment or pass `--storage-dir ./storage`.
The shared mounted-volume guard still applies. For a deliberately local scratch
run, set `ALIX_REQUIRE_MOUNTED_VOLUME=false`; `--offline` does not bypass storage
safety. Credentials and personal paths belong only in the ignored local `.env`.

Each CLI invocation validates and ingests the selected corpus afresh, exports its
seed files to `settings.datasets_dir/knowledge_corpus`, and replaces local indexes:

| Under `settings.milvus_dir` | Purpose |
| --- | --- |
| `vectors.npz` | Normalized float32 vectors; no pickle loading |
| `chunks.jsonl` | Chunk text, metadata and citations in vector row order |
| `bm25_index.json` | Validated chunks and bilingual tokenized corpus |
| `manifest.json` | CLI embedding model, dimension and corpus counts |

Keep these files together. Re-ingest after changing corpus, embedding model,
dimension or tokenizer; equal dimensions do not make different models compatible.
The local files are suitable for a single writer; concurrent production writes
should use the server adapters. `LocalNumpyVectorStore(storage_dir)` and
`LocalBM25Store(storage_dir)` accept the **storage root**, appending `milvus`
themselves. Their `save()`/`load()` methods support subsequent Python sessions.

## Corpus and chunking

The checked-in [seed corpus](../../data/samples/knowledge_corpus) contains 46
original bilingual teaching documents: 16 grammar guides (A1–C2), 14 realistic
scenario dialogues and 16 IELTS practice items (B1–C2). Four sections per document
produce 184 chunks with the default settings. Grammar covers all sixteen tags
in the specification. Scenarios include clarification, negotiation, complaints,
interviews and service encounters, with role practice and error contrasts.

Exam items contain original prompts, foundation/advanced sample answers,
follow-up strategies and limits on the advice. AI/education and environmental
action each span Part 2 and Part 3. Explicit contrast documents distinguish
Speaking contractions from Academic Writing conventions, and British from American
collective-noun agreement. These are contextual differences, not universal bans.
CEFR labels describe material difficulty; illustrative band-oriented answers are
not official examiner scores or guaranteed outcomes. See the
[sample-data provenance policy](../../data/samples/README.md).

`load_corpus(path)` accepts a JSONL file, a directory of JSONL/Markdown files,
or one Markdown document with JSON metadata front matter:

```markdown
---
{"doc_id":"example","source_type":"grammar_guide","title":"Present perfect","cefr_level":"B1","grammar_tags":["present_perfect"],"topic_tags":["experience"]}
---
## Rule and example
Use have/has + past participle: I have finished my homework.
```

The loader validates every record and rejects duplicate document IDs. Do not put
ordinary README files in a corpus directory: Markdown files require metadata.
`export_corpus(datasets_dir, source)` validates before copying seed files.

`StructuredKnowledgeChunker(max_chunk_chars=550, chunk_overlap=64)` parses `##`
and `###` headings, preserving hierarchy and ignoring headings inside fenced
blocks. Paragraphs, contiguous bullet examples and speaker exchanges stay together
where possible. Oversized prose is split on sentence/newline boundaries, with
whole-unit overlap up to the requested budget. Fenced blocks, paired bullet
examples, dialogue turns and indivisible long sentences may exceed the nominal
character limit to preserve meaning; overlap is omitted when it cannot fit safely.
Every indexed chunk starts with
`[source_type | CEFR level | title > section]`. A deterministic SHA-256 prefix
identifies the document/section/index; `citation_label` retains `doc_id#section`.
`version_note` remains in the source document; register contrasts are also explicit
in chunk content so isolated retrieval preserves their scope.

## Retrieval architecture

1. Embed the query and recall dense candidates (15 by default).
2. Independently recall BM25 candidates (15 by default).
3. Deduplicate by chunk ID, retain both channel ranks/scores and compute weighted
   RRF: `dense_weight/(60+dense_rank) + bm25_weight/(60+bm25_rank)`.
4. Multiply fused scores by `1.15` when learner weak tags match (configurable).
5. Rerank the top 15 fused candidates and return the requested top-k (default 5).

The tokenizer lowercases ASCII words, numbers and apostrophes, and emits Chinese
unigrams plus overlapping bigrams. Local feature hashing uses stable BLAKE2b signed
features and character trigrams; it is a deterministic lexical baseline, with
less semantic generalisation than a learned embedding model. Offline reranking
combines candidate-pool IDF-weighted token coverage, exact phrase bonus and an RRF
tie-breaker. No benchmark labels or document IDs participate in retrieval scoring.

`RetrievalFilter` supports any-match `grammar_tags`, allowed `source_types`, and
an inclusive `max_cefr_level` ceiling (`cefr_rank` A1=1 through C2=6). Local stores
filter before selecting top-k; server adapters push constraints into their queries
and defensively validate returned metadata. `None` means unconstrained; an explicit
empty list matches nothing. `boost_grammar_tags` only changes fusion priority,
preserving other general candidates. A reranker can change that priority again.

```python
from alix_common import get_settings
from projects.tutor_agent.knowledge import RetrievalFilter
from projects.tutor_agent.retrieval import (
    HybridRetrievalPipeline,
    LexicalOverlapReranker,
    LocalBM25Store,
    LocalHashNgramEmbedder,
    LocalNumpyVectorStore,
)

settings = get_settings()
# After running CLI ingestion with --embedder local:
pipeline = HybridRetrievalPipeline(
    LocalHashNgramEmbedder(),
    LocalNumpyVectorStore(settings.storage_dir).load(),
    LocalBM25Store(settings.storage_dir).load(),
    LexicalOverlapReranker(),
)
response = pipeline.retrieve(
    "现在完成时怎么表达持续时间",
    filters=RetrievalFilter(max_cefr_level="B1", boost_grammar_tags=["present_perfect"]),
)
for candidate in response.candidates:
    print(candidate.chunk.citation_label, candidate.final_score)
print(response.stage_timings_ms)
```

All stages use shared `track_stage` logs; the response also reports embedding,
dense, BM25, fusion, rerank and total timings in milliseconds. With no reranker,
`final_score` is RRF; otherwise it is the reranker score. Empty queries and
nonpositive top-k return no candidates. Missing indexes must be ingested before use.

## Cloud and server adapters

`--embedder` defaults to local with `--offline` or a missing API key; otherwise it
selects DashScope. `--reranker` defaults to lexical. An explicit DashScope selection
requires `DASHSCOPE_API_KEY`; `--offline` rejects cloud adapter selections.

```sh
.venv/bin/python scripts/ingest_and_query_kb.py --embedder dashscope \
  --reranker dashscope --reranker-model qwen3-rerank \
  --query 'How can AI support language learning?'
```

Cloud calls send query/corpus text to the configured provider and may incur charges.
`OpenAICompatibleEmbedder` accepts an injected SDK or HTTP client and configurable
base URL/model (including vLLM-hosted BGE). It clamps batches to ten, reorders
responses by input index, validates them and normalizes vectors. SDK retries are
disabled; application retries cover connection, timeout, rate-limit and server
errors for up to three attempts, matching the shared LLM router policy.

`DashScopeGTEReranker` uses the official REST request/response shape. It defaults to
`gte-rerank` to preserve the Phase 1 contract and accepts a model override. The
[current DashScope documentation](https://help.aliyun.com/zh/model-studio/text-rerank-api)
announces that `gte-rerank` was retired on 2026-05-30; choose a model supported by
your account for live use. Timeout, network, HTTP 429 and 5xx errors retry up to
three times, then use the configurable lexical fallback and log an `error_code`.
`fallback_reranker=None` propagates failure. Authentication/bad requests and malformed
responses fail explicitly. Fallback does not silently change model names. Close
owned clients when finished; injected reranker HTTP clients remain caller-owned.
The OpenAI SDK owns its injected HTTP transport, following the Phase 0 convention.

Optional `HuggingFaceBGEEmbedder` (`BAAI/bge-m3`) and `HuggingFaceBGEReranker`
(`BAAI/bge-reranker-v2-m3`) import `sentence-transformers` only at first use. That
optional package and model weights are not needed for offline tests. Supply
`cache_dir=settings.hf_cache_dir` and a suitable `device` when using them.

To use production services, substitute `MilvusVectorStore(uri=...)` and
`ElasticsearchBM25Store(url=...)` in the same pipeline. Both accept injected official
clients for authentication/custom transport, implement idempotent `add` upserts
and expose `close()`. Create a new collection/index when changing models or schema.
Milvus quick setup uses a string primary key, normalized inner-product vectors,
scalar metadata and a dynamic JSON grammar-tag array (`json_contains_any` filters).
See [Milvus search API](https://docs.zilliz.com/reference/python/python/Vector-search).
Elasticsearch creates keyword tag/source fields, an integer CEFR rank and text
fields using BM25. Its bool query uses `multi_match` on `indexed_text` and `title^2`,
plus terms/range filters; see [multi-match DSL](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-multi-match-query).
The server's standard analyzer is distinct from the local bilingual tokenizer;
production analyzer tuning and service deployment are outside this seed benchmark.
Server/remote adapters are contract-tested with mocks; live services, cloud model
availability and optional GPU models have not been exercised by unit tests.

## Phase 2 conversation engine

The conversation engine uses a compiled LangGraph `StateGraph`, with explicit
conditional edges and a single bounded query-rewrite loop:

```mermaid
flowchart TD
    START --> load_context
    load_context --> plan_and_run_tools
    plan_and_run_tools --> retrieve
    retrieve -->|weak recall and rewrite_count < 1| rewrite_query
    rewrite_query --> retrieve
    retrieve -->|otherwise| verify_evidence
    verify_evidence -->|supported| generate_answer
    verify_evidence -->|unsupported or out of domain| refuse_answer
    generate_answer --> persist_state
    refuse_answer --> persist_state
    persist_state --> END
```

`load_context` reads both the learner and session from Redis. Follow-ups beginning
with phrases such as “那…” or “再举个…” combine the active topic anchor with the
current question, rather than discarding the earlier context. Generation sees
recent history, source text with citation labels, tool results, and the learner's
CEFR level, weak grammar tags, target exam and recent mistakes. Each response has
a request ID, node timings, rewrite diagnostics, evidence reason and tool results.

Retrieval first applies the learner's inclusive CEFR ceiling and soft weak-tag
boosts; it never treats weaknesses as a hard topic allow-list. Empty or weak recall
(default score below 0.28, or no meaningful lexical overlap) triggers at most one
bilingual canonical rewrite. The local map covers experience versus absence,
past regrets, missed flights, relative-clause commas and other speaking concepts.
Online mode can also expand the query through the chosen provider.

On a weak retry, retrieval allows two CEFR levels of headroom. If those still
exclude the topic, a final unrestricted probe must pass the same evidence checks
before its results are used. For example, A2 plus two levels is B2, while the
inversion guide is C1. This probe lets an A2 learner ask “Not only 倒装句怎么用”
without a false refusal. **The explanation template remains A2**: higher-level
source access does not reassess the learner's proficiency. Responses disclose
the widened retrieval scope. The offline foundation renderer extracts short
Chinese source clauses and English examples of at most ten words instead of
dumping an advanced paragraph at the learner.

Evidence verification rejects explicit non-language-learning requests such as
stock picks or recipes. Other questions require a candidate score of at least
0.18 and at least 0.16 meaningful query coverage against the source title/body,
with content overlap in the body (or an exact short topic query). Verification uses
the original standalone question, including the existing topic on follow-ups, rather
than rewrite-added terms. IELTS and country/dialect wrappers do not count as content.
Bare auxiliaries `have`/`has`/`had` are excluded, while `been`/`gone` remain meaningful.
Two-term queries require both terms, and retrieval widening checks original-intent
support even after rewriting. An A2 learner can therefore retrieve the B1 present-perfect
contrast without incidental “have to” or “been coughing” examples blocking headroom.
The same support filter limits generation/citations. Hash-vector noise or a matching
title alone cannot establish support for a detailed factual request. Validated
English expression polishing can proceed on the learner's supplied sentence.
Unknown grammar drills request a reference example instead of inventing a rule.
The score defaults are calibrated for the local lexical reranker; configure
`min_recall_score` and `min_evidence_score` when using another scoring scale.

Generation uses three pedagogy templates: A1/A2 Chinese step-by-step guidance,
B1/B2 bilingual rules and spoken contrasts, and C1/C2 register/pragmatics analysis.
Prompts require inline evidence citations and explicit regional/register scope.
A post-check removes generated `doc_id#section` labels outside the actual evidence
and tool provenance. If an LLM omits every citation, the service appends a verified evidence label.
A label confirms provenance; it does not independently prove an arbitrary assertion. This validates provenance, not every semantic claim
of a live model. Provider failures fall back to deterministic source-based output.
Refusals always have an empty citation list and preserve the previous topic anchor.

### Redis and Python API

`create_redis_client()` returns a private `fakeredis.FakeRedis` with decoded string
responses. Empty URLs and `fakeredis` URLs use that mode; real URLs use
`redis.Redis.from_url`. A failed real Redis connection is surfaced rather than
silently discarding durable session data. Share the same client or a
`fakeredis.FakeServer` when multiple local facades should share memory. fakeredis
does not persist across CLI processes; configure real Redis to resume a lesson.

Both profiles (`alix:profile:{learner_id}`) and sessions
(`alix:session:{session_id}`) receive a refreshed TTL on writes. Configure
`ALIX_REDIS_URL` and `ALIX_SESSION_TTL_SECONDS` (default 604800). Stored history
keeps the latest 40 **messages**, while deduplicated citation history survives
windowing. A learner cannot load a session owned by another learner ID. Serialize
concurrent requests for the same session; this facade is a sequential lesson
service, not a distributed transaction or authentication layer.

```python
from projects.tutor_agent.graph import TutorAgentService
from projects.tutor_agent.memory import RedisTutorStore, create_redis_client
from scripts.run_tutor_demo import build_demo_pipeline

store = RedisTutorStore(create_redis_client())
profile = store.get_or_create_profile("learner", default_cefr="B1",
                                      weak_grammar_tags=["present_perfect"])
service = TutorAgentService(build_demo_pipeline(), store)
first = service.chat("去过和去了没回英语咋说", session_id="lesson", learner_id="learner")
second = service.chat("那 since 和 for 呢？", session_id="lesson", learner_id="learner")
report = service.generate_report("lesson", "learner")
print(second.answer)
print(report.summary_markdown, report.practice_checklist)
```

Supply `router=LLMClientRouter(settings)` and `provider=LLMProvider.DEEPSEEK`
to select a configured provider. Without a
router, all generation and tool planning are deterministic. `build_tutor_graph`
also exposes the compiled graph directly for `invoke`, `stream` and topology
inspection. `generate_lesson_report` returns validated summary/practice JSON when
the provider succeeds; missing configuration, provider errors or malformed output
produce a deterministic CEFR-aware report with at least three practice items.
Reports count learner questions in the retained history window, preserve full
citation history and use only the profile's assessed weak tags.

### Function Calling and MCP

`TutorToolset` implements these capabilities:

| Tool | Inputs and behavior |
| --- | --- |
| `search_speaking_topics` | Keyword (1–120 characters), CEFR, exam/scenario/any, top-k 1–8; filters to speaking exams and scenario dialogues. |
| `polish_spoken_expression` | Sentence (2–500 characters), target CEFR and casual/IELTS/business register; validates LLM JSON or diagnoses common grammar slips locally. |
| `generate_weakness_drills` | Validated lowercase grammar tag, CEFR and count 1–5; returns structured prompts and reference patterns from matching grammar guides. |

All inputs reject extra keys and trim whitespace. `ToolExecutor.openai_tool_schemas()`
derives OpenAI Function Calling definitions from those Pydantic models. Online
planning sends them with `tool_choice="auto"`; explicit high-confidence correction,
drill and topic-search requests bypass the planner. No more than three model-planned
tool calls are executed in one turn. Invalid input, malformed JSON and unknown
tools fail immediately with a structured error and no retry.

Transient tool failures retry up to three total attempts under an eight-second
execution budget. Tool-backed router calls use one provider attempt each to avoid
nested retries. Exhaustion, timeouts and nontransient failures return
`ok=True, degraded=True` with an error type and deterministic fallback. Fallbacks
use a preloaded local corpus and rules, never the failing remote retrieval service.
Python cannot terminate a running thread: the caller returns without waiting for
the timed-out worker, but its in-flight I/O can continue until its transport timeout.
Configure provider timeouts appropriately; the thread boundary is not process
isolation. The executor propagates request context into workers for tracing.

```python
from projects.tutor_agent.tools import ToolExecutor, TutorToolset
from projects.tutor_agent.tools.mcp_server import create_tutor_mcp_server

executor = ToolExecutor(TutorToolset(build_demo_pipeline()))
schemas = executor.openai_tool_schemas()
result = executor.execute("polish_spoken_expression",
                          {"learner_sentence": "I have went home."})
server = create_tutor_mcp_server(executor)
# Starts official MCP over stdio; application logs go to stderr.
server.run(transport="stdio")
```

The factory uses `from mcp.server.fastmcp import FastMCP` on official SDK v1.
The installed SDK is v2.3.0, which renamed that class to `MCPServer`; the factory
falls back to the **official SDK class**, not a replacement implementation.
See the [official migration guide](https://py.sdk.modelcontextprotocol.io/v2/migration/#fastmcp-renamed-to-mcpserver).
Both SDK versions register the same three named tools and delegate to the executor.

### Demo and verification

```sh
.venv/bin/python scripts/run_tutor_demo.py --offline --generate-report
.venv/bin/python scripts/run_tutor_demo.py --offline --cefr A2 \
  --message 'Not only 倒装句怎么用' --session-id beginner
.venv/bin/python scripts/run_tutor_demo.py --provider deepseek --generate-report
.venv/bin/python scripts/run_tutor_demo.py --offline --mcp
.venv/bin/pytest
.venv/bin/ruff check .
```

`--message` can be repeated. `--learner-id`, `--weak-grammar-tag`, `--session-id`,
`--cefr`, and `--redis-url` support custom lessons; existing profiles take precedence
over creation defaults. Live mode loads the usual `.env`/environment settings.
Offline mode ignores `.env`, never constructs an LLM router, always uses fakeredis,
and builds the seed indexes in memory without initializing storage. Tests run from
temporary directories with runtime environment variables removed; subprocess tests
also set `ALIX_REQUIRE_MOUNTED_VOLUME=false` and never use the checkout's `.env`.

## Evaluation

`--run-eval` runs the fixed `MINI_BENCHMARK` in the CLI module across all three
sources without learner filters. Custom query filters apply only to `--query`.
For each query, Recall@5 is the fraction of its relevant **document IDs** appearing
among the five returned **chunks**. Repeated chunks from one document count once.
The final score is the mean of the twenty per-query recalls. Four multi-document
questions require both relevant documents for full credit. The CLI prints misses
and per-stage mean latency, and exits nonzero below 0.85.

The deterministic local baseline achieves **1.000** on this 20-query seed benchmark.
This small development benchmark is not evidence of generalisation to unseen
learner questions. Cloud/server retrieval may produce different rankings; validate
those configurations separately. Tests also cover metadata leakage, persistence,
atomic chunking, HTTP retry/fallback, weighted fusion and subprocess `.env` isolation.


## Phase 3 HTTP 服务 / FastAPI API

已有 `.venv` 环境可直接运行，无需安装或同步依赖。从仓库根目录启动：

```sh
.venv/bin/uvicorn projects.tutor_agent.api.app:create_default_app --factory --port 8000
curl -s http://localhost:8000/healthz
```

`create_default_app()` 读取正常环境及 `.env`；导入模块本身不读取配置、不创建客户端。
测试使用 `create_app(service, AlixSettings(_env_file=None))` 注入本地服务。
OpenAPI 位于 `/docs`，默认服务的 `vllm` 配置标志只表示 token 配置存在，不表示端点已连通。

| Method | Endpoint | Contract |
|---|---|---|
| GET | `/healthz` | environment、184 indexed chunks、Redis ping、provider configuration、canary readiness |
| GET / PUT | `/v1/profiles/{learner_id}` | 返回或更新 CEFR、weak grammar tags、target exam，保留练习记录 |
| POST | `/v1/chat` | 完整 `TutorTurnResponse`：answer、citations、refusal、rewrite、tools、timings |
| POST | `/v1/chat/stream` | `text/event-stream`：meta → retrieval → delta* → done |
| POST | `/v1/sessions/{session_id}/report` | 请求体 learner_id，返回结构化 LessonReport |

```sh
curl -s -X PUT http://localhost:8000/v1/profiles/demo \
  -H 'Content-Type: application/json' \
  -d '{"cefr_level":"A2","weak_grammar_tags":["present_perfect"],"target_exam":"IELTS Speaking"}'

curl -s http://localhost:8000/v1/profiles/demo

curl -s http://localhost:8000/v1/chat \
  -H 'Content-Type: application/json' -H 'X-Request-ID: lesson-001' \
  -d '{"message":"去过和去了没回来英语咋说？","learner_id":"demo","session_id":"lesson"}'

curl -s http://localhost:8000/v1/sessions/lesson/report \
  -H 'Content-Type: application/json' -d '{"learner_id":"demo"}'
```

Chat 输入 message 长度 1–2000，session_id/learner_id 为 1–128；空白输入返回 422。
`cefr_level` 和 `weak_grammar_tags` 是可选的即时 profile patch；省略字段保留已有值，
传空列表清空弱项。A1/A2 使用 FOUNDATION，B1/B2 使用 INTERMEDIATE，C1/C2 使用 ADVANCED。
同一 session 被其他 learner 访问返回 409。ID 归属检查不等于身份认证；公开部署前应接入
网关鉴权，并对同一会话串行写入。当前状态存储不是分布式事务锁。

### SSE 协议 / Wire protocol

```sh
curl -N http://localhost:8000/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -H 'X-Request-ID: stream-001' -H 'X-Canary-Track: canary' \
  -d '{"message":"现在完成时 have been to 和 have gone to 怎么区分？","learner_id":"demo","session_id":"stream-lesson"}'
```

每帧严格为 `event: name`、一行 `data: JSON`、空行；JSON 内的换行会转义。
响应设置 `Cache-Control: no-cache` 和 `X-Accel-Buffering: no`。

| Event | Payload / 语义 |
|---|---|
| `meta` | request_id、session_id、learner_id；开始关联追踪 |
| `retrieval` | rewrite_count、rewritten_query、evidence_sufficient、evidence_reason、candidate_citations |
| `delta` | `{ "content": "..." }`；按顺序拼接即可得到保存的完整答复 |
| `done` | request_id、refused、经过白名单校验的 citations、tool_calls、stage_timings_ms；已持久化 |

在线模式调用 router 的 AsyncOpenAI `stream=True`。引用标签跨 token 分包时暂存未闭合括号，
完整后按同步生成相同的白名单移除伪造引用。生成完全没有合法引用时，末尾追加
`参考依据：[真实标签]` delta。客户端应以 `done.citations` 为最终来源集合。

本地或未配置 provider 时，按 48 字符分块输出来源说明；证据不足时分块输出拒答，
`done.refused=true` 且 citations 为空。在线请求起始失败或中途断流时，输出本地有据答复；
已经发送的文字无法撤回，因此中途失败追加明确的 `grounded fallback` 补充，保存内容与
客户端拼接内容一致。断开且生成尚未完成的会话不会作为完整 assistant turn 保存。
流中断且没有收到 done 时，客户端应视为未完成请求，不自动假定已保存。

HTTP middleware 校验 `X-Request-ID` 为 1–64 位 ASCII 字母/数字/短横线，否则生成 12 位
hex ID；该 ID 贯穿节点、响应头和整个流生命周期。`X-Canary-Track: canary` 回显 canary，
其他值为 stable。它验证灰度元数据传播，流量分配仍由上游网关完成。
`http.request` 日志包含 elapsed_ms、HTTP status、method、track，不写 learner message。

## Phase 3 四分类评测 / Evaluation methodology

```sh
.venv/bin/python scripts/run_tutor_eval.py --offline
# Optional output root; contains datasets/ and artifacts/.
.venv/bin/python scripts/run_tutor_eval.py --offline --output-dir ./storage/eval

# Live generation + separate DeepSeek judgment; credentials must be configured.
.venv/bin/python scripts/run_tutor_eval.py --chat-provider dashscope \
  --judge-provider deepseek --online-limit 20
.venv/bin/pytest
.venv/bin/ruff check .
```

`--provider` 是 `--chat-provider` 的别名；`--online-limit` 范围 0–300，默认 0。
`--offline` 禁止与正数 online-limit 混用。纯本地运行不读取 `.env`、不构造 HTTP 客户端、
不连接真实 Redis；显式 shell 环境仍可指定存储路径，挂载保护仍生效。完整 300 条运行
共享实际 tutor 节点、检索阈值、引用校验与持久化步骤，保留检索诊断以供归因。

| Category | Count | Learner task |
|---|---:|---|
| answerable | 150 | 覆盖全部 46 文档，解释、纠错、口语应用、CEFR 问法；非标题复制 |
| unanswerable | 60 | 30 个通用域外请求 + 30 个近域难负例：其他语言语法、GRE/GMAT、签证收据、学费排名、声学测量、公证费用 |
| multi_doc | 45 | 每条精确两个 expected doc IDs；AI 工具/教育、环保行动/政策、语法/情景综合 |
| conflict | 45 | 缩写的口语/写作语域，集合名词英/美差异，which/that 编辑偏好，wish were/was 语域 |

builder 中手写的意图差异构成 300 个唯一问题，重复调用顺序与内容固定，无编号填充或
随机文档标题拼装。`expected_doc_ids` 仅用于评分，绝不传给检索或生成。
API/演示默认 retrieval 为 top-5 chunks；本地 factory 对单文档最多保留两个 chunk，
给跨源证据留出位置。通用 pipeline 默认不限制单文档数量，以保持 adapter 契约。
改写保留原问题并扩展语言概念，不使用评测样本 ID 或 expected labels。

`data/samples/eval_preview_20.jsonl` 是每类 5 条的分层预览。完整数据写入
`settings.datasets_dir/tutor_eval_300.jsonl`；报告写入
`settings.artifacts_dir/tutor_eval_report.json` 与 `tutor_eval_report.md`。
JSON 包含所有问题的实际答案、检索标签与原文、引用、规则判定、judge 来源和失败类别；
Markdown 包含分类表、归因计数及至多 10 条具体失败和修复建议。生成数据及报告不提交 Git。

### 指标定义与实测 / Metrics and measured baseline

2026-12-12，本地 hash embedding + lexical reranker，未使用云端模型：

| Metric | Measured | Denominator / 判定 |
|---|---:|---|
| Recall@5 | **0.9229** | 240 个知识问题的逐查询文档召回均值；双文档只命中一个计 0.5 |
| citation_accuracy | **0.9776** | 223 个未拒答知识问题；非空引用全部合法且至少一个属于 expected doc |
| unanswerable_refusal_rate | **1.0000** | 60 条全部拒答且引用为空；目标 ≥ 0.80 |
| conflict_both_sides_rate | **0.7111** | 45 条；覆盖预期来源且答案中体现双方上下文 |
| seed judge/gold agreement | **1.0000** | 30 个固定校准答复；24 正例、6 人为损坏的负例 |
| elapsed | **约 1.5 s** | 300 条本地节点评测，不含解释器启动；目标 < 5 s |

分类 Recall@5：answerable 0.9533、multi_doc 0.8111、conflict 0.9333；unanswerable
不定义 recall，报告为 null。知识问题的 17 次拒答不会进入 citation_accuracy 分母，但仍计入
失败归因和相应召回/拒答指标。当前 47 个 Bad Cases：检索遗漏 30、拒答边界 11、生成/引用 6。
每次运行延迟依机器变化，以导出的 JSON 为准。

这些是**同语料开发集**结果，概念改写和拒答边界也在此过程中调试过，不能当作未见用户的
泛化能力。当前 60 条拒答中，25 条来自通用领域边界，35 条因原始问题缺乏来源内容支持，
返回 `insufficient_evidence`。领域 guard 不含评测专有名词黑名单；泛化的考试/国家词也不计入
内容依据。当前 authored set 全部拒答，1.00 不代表真实世界边界完美。词面证据门会保守拒答
部分有答案的问题，也不能证明所有已放行问题都获得了充分的语义蕴含支持。应增加未见同义改写、混合意图、合法英语表达请求和更广语料后复测。

### Judges 与 30 条校准 / Human alignment boundary

`OfflineRubricJudge` 确定性检查来源忠实的代理信号（合法引用）、完整召回、正确拒答与冲突语境。
它无法证明每一句自然语言推理都由引用推出。`LLMJudge` 默认 DeepSeek `deepseek-chat`，向 judge
提供实际问题、答案和检索原文，要求 1–5 分 faithfulness/helpfulness、overall_pass 和 rationale。
支持纯 JSON 或 fenced JSON；HTTP 失败、格式错误、越界分数都会回退本地 rubric，并记录
fallback_reason / judge source，绝不把回退分数冒充在线 judge。
在线生成的 source / error 和 generation fallback 数量也单独记录。

**校准真实性说明：** 30 条 `human_gold_pass` 目前是仓库作者式的种子校准标签，并无独立真人
标注证据，`annotation_source` 和报告均明确写明 pending independent human review。
标签绑定固定 `gold_response`（真实原文引用或故意错误的引用/拒答），不绑定不断变化的模型输出。
agreement 比较 judge 对这些固定答复的判断与种子标签；每条真实 tutor 输出仍另外评分。
因此 1.00 只验证校准管线一致性，不能声称已完成真人一致性研究。正式使用应由审阅者逐条
检查、修改标签与 annotation_source，再冻结版本；不能按 judge 结果反推所谓人工标签。

在线模式始终保留完整 300 条本地基线，另外选 N 条做在线生成与在线 judge，结果位于
`online_results` 和 `online_summary`，不覆盖基线。20 条时每类 5 条，优先校准项；不可答项
先经过证据门拒答，再交 judge。校准快照的 judge 请求与实际生成答复的 judge 请求独立，
20 条均为校准项时最多额外产生 20 次校准判断。云端运行会发送学习内容并产生费用。
未配置任一选定 provider 会在运行前报错。当前在线路径由 HTTP/mock 测试验证，尚无 live benchmark。

### Bad Case 根因 / Attribution

```mermaid
flowchart TD
    Failure[Failed query] --> Atomic{Source contains evidence but chunks break it?}
    Atomic -->|yes| Chunk[chunking_granularity]
    Atomic -->|no| Recall{Recall below 1?}
    Recall -->|yes| Miss[retrieval_miss]
    Recall -->|no| Refusal{Wrong refusal decision?}
    Refusal -->|yes| Boundary[refusal_boundary]
    Refusal -->|no| Output[generation_or_citation]
```

| Stage | Diagnosis and remediation |
|---|---|
| chunking_granularity | 原文存在所需关联但单块丢失；须提供 source/chunk evidence 诊断标志，保留规则与示例原子性并重建索引 |
| retrieval_miss | 任意预期文档未进入 top-5；检查 query、CEFR 过滤、双路 rank、pool 与 reranker |
| refusal_boundary | 已有合格证据却拒答，或不可答请求被放行；检查事实请求意图与阈值 |
| generation_or_citation | 召回正确但缺引用、伪引用、冲突未说明或 judge 未通过；约束输出与引用 |

单条可同时有多种失败，primary stage 按上表优先级唯一归因，所有原始判定保留在 JSON。
单凭召回低不能认定切块错误；真实切块诊断需源文/块对照证据。无此证据时归到 retrieval_miss。

## 容器交付 / Docker deployment

```sh
cp .env.example .env
mkdir -p storage
# Linux bind mount must be writable by container UID 10001.
# Set ownership for this dedicated output directory when needed:
# sudo chown 10001:10001 storage

docker compose up --build -d
docker compose logs -f tutor-api
curl -s http://localhost:8000/healthz
docker compose exec tutor-api python scripts/run_tutor_eval.py --offline

# Optional infrastructure: set ALIX_MINIO_ROOT_USER / ALIX_MINIO_ROOT_PASSWORD
# in your local .env before starting this profile.
docker compose --profile full-search up -d
# Stop services, retaining named data volumes.
docker compose --profile full-search down
```

默认 tutor-api + Redis，8000 是唯一对外端口；Redis 使用 AOF 与 named volume。
`./storage:/app/storage` 保存评测产物，`.env` 中宿主存储路径与 Redis URL 会被容器内的
固定环境变量覆盖，防止把宿主路径带入镜像配置。Docker build context 排除 `.env`、`.venv`、
日志、存储和 Git 元数据。构建通过 uv 导出 frozen lock、校验依赖 hashes 并安装项目，
Python 3.12 slim runtime 以 UID 10001 启动 uvicorn factory，内置 HTTP/Redis healthcheck。

full-search 包含 Elasticsearch 8.15.0 和 Milvus 2.4.13 standalone（etcd + MinIO 依赖、
独立卷与健康检查）。MinIO 凭据只从环境读取，不在仓库写入固定密钥；只有启用 profile
才需要填写。此开发基础设施仅在 Compose 网络内通信，Elasticsearch 关闭认证，生产环境
需配置网络边界、TLS、凭据管理和容量规划。搜索 adapter 的接入方法见上文 Python 示例。

当前环境没有 Docker CLI/daemon，因此仅完成 Dockerfile/Compose 静态契约测试，未声称镜像
构建或容器实际启动成功。Linux/Python 3.12 容器验证与 live provider 分数需在目标环境复核。

## 文件索引 / Implementation map

| Location | Responsibility |
|---|---|
| `knowledge/`, `retrieval/` | 文档/块模型、原子切块、向量/BM25、RRF、reranker、后端 adapter |
| `graph/`, `memory/`, `profile/`, `tools/` | LangGraph、Redis、CEFR 教学、报告与 MCP |
| `api/schemas.py`, `api/app.py` | 输入模型、工厂、ASGI tracing、SSE 与同步接口 |
| `eval/models.py`, `eval/dataset_builder.py` | 四分类数据契约、300 条构造与预览/完整导出 |
| `eval/judge.py`, `eval/evaluator.py` | judges、固定快照校准、指标、Bad Case、报告 |
| `../../scripts/run_tutor_eval.py` | CLI 参数、配置边界、在线抽样与输出目录 |
| `../../tests/test_phase3_api_and_eval.py` | API/SSE、指标阈值、失败分支、CLI、容器契约 |
