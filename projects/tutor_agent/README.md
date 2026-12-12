# Alix English Speaking AI Tutor

Phase 1 implements knowledge ingestion and hybrid retrieval. The tutor graph,
learner-profile service, MCP tools and streaming API remain future work.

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
0.18 and meaningful content overlap; hash-vector noise is insufficient. Validated
English expression polishing can proceed on the learner's supplied sentence.
Unknown grammar drills request a reference example instead of inventing a rule.
The score defaults are calibrated for the local lexical reranker; configure
`min_recall_score` and `min_evidence_score` when using another scoring scale.

Generation uses three pedagogy templates: A1/A2 Chinese step-by-step guidance,
B1/B2 bilingual rules and spoken contrasts, and C1/C2 register/pragmatics analysis.
Prompts require inline evidence citations and explicit regional/register scope.
A post-check removes generated `doc_id#section` labels outside the actual evidence
and tool provenance. If an LLM omits every citation, the service attaches a real
source excerpt with its label. This validates provenance, not every semantic claim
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
