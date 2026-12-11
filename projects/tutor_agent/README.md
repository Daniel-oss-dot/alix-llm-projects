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
