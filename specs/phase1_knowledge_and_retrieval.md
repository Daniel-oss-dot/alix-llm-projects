# Phase 1 Engineering Specification: Knowledge Corpus, Structure-Aware Chunking & Dual-Path Hybrid Retrieval with Reranking

## 1. Objective
Implement the complete **Knowledge Ingestion + Hybrid Dual-Path Retrieval (Milvus Vector + BM25 Lexical) + Reranking** subsystem for **Project 1 (`projects/tutor_agent`)**, matching the exact architectural claims in the Alix AI Speaking Tutor design:
1. **Three Structured Knowledge Sources**:
   - `grammar_guide` (语法讲解: CEFR A1–C2 grammar rules, error contrasts, sentence patterns)
   - `scenario_dialogue` (场景话题语料: spoken functional dialogues, workplace/daily collocations, pitfalls)
   - `speaking_exam_bank` (口语考试题库: IELTS Speaking Part 1/2/3 prompts, band-stratified sample answers, follow-up strategies, including multi-document topics and nuanced/conflicting register guidance for evaluation)
2. **Structure-Aware Parsing & Breadcrumb Chunking**:
   - Prevents splitting pedagogical rule/example pairs or dialogue turns.
   - Prepends hierarchical context breadcrumbs (`[source_type | CEFR <level> | <title> > <section>]`) to every chunk to boost retrieval recall and preserve answer provenance (`citation_label`).
3. **Learner-Adaptive Metadata Filtering**:
   - Supports filtering at retrieval time by `max_cefr_level` (`A1`..`C2`), `source_types`, and `grammar_tags` (prioritizing or filtering learner weak points).
4. **Dual-Path Recall (Dense Vector + BM25) + Weighted RRF + Cross-Encoder / API Reranking**:
   - Supports both **zero-daemon local persistence** (stored under `settings.milvus_dir` on external storage) AND **production server adapters** (`pymilvus.MilvusClient` + `elasticsearch.Elasticsearch`).
   - Supports **Alibaba DashScope** (`text-embedding-v3` with strict `batch_size <= 10` limit, and `gte-rerank` HTTP API), optional local HuggingFace **`BAAI/bge-m3` & `BAAI/bge-reranker-v2-m3`** lazy adapters, and deterministic offline **`LocalHashNgramEmbedder` & `LexicalOverlapReranker`** (for zero-network unit testing and graceful timeout fallback).

---

## 2. Files & Modules to Implement

```text
data/
└── samples/
    └── knowledge_corpus/
        ├── grammar_guides.jsonl          # >= 16 rich multi-section CEFR A1-C2 grammar documents
        ├── scenario_dialogues.jsonl      # >= 14 rich multi-section spoken scenario documents
        └── speaking_exam_bank.jsonl      # >= 16 rich multi-section IELTS Part 1/2/3 documents (incl. multi-doc & register-conflict pairs)
projects/
└── tutor_agent/
    ├── __init__.py
    ├── README.md                         # Updated with Phase 1 architecture & CLI usage
    ├── knowledge/
    │   ├── __init__.py
    │   ├── models.py                     # Pydantic models: CEFRLevel, SourceType, KnowledgeDocument, KnowledgeChunk, RetrievalFilter, RetrievedCandidate
    │   ├── corpus_loader.py              # Load & validate JSONL/Markdown seed corpus + export/copy to external storage datasets_dir
    │   └── chunker.py                    # StructuredKnowledgeChunker (Markdown heading parser, atomic block preservation, breadcrumb header injection, sentence-safe split with overlap)
    └── retrieval/
        ├── __init__.py
        ├── tokenizer.py                  # Bilingual (English words + CJK unigrams & bigrams) tokenizer for BM25 & lexical overlap
        ├── embedders.py                  # Embedder protocol + OpenAICompatibleEmbedder (DashScope/vLLM/bge-m3, batch_size<=10) + HuggingFaceBGEEmbedder (lazy) + LocalHashNgramEmbedder
        ├── vector_store.py               # VectorStore protocol + LocalNumpyVectorStore (.npz + .jsonl in milvus_dir) + MilvusVectorStore (pymilvus.MilvusClient adapter with filter expressions)
        ├── bm25_store.py                 # LexicalStore protocol + LocalBM25Store (rank_bm25 persisted index + metadata pre/post filter) + ElasticsearchBM25Store (official elasticsearch client bool query + filters)
        ├── reranker.py                   # Reranker protocol + DashScopeGTEReranker (official text-rerank REST endpoint + tenacity retry + fallback) + HuggingFaceBGEReranker (lazy) + LexicalOverlapReranker
        └── hybrid_retriever.py           # HybridRetrievalPipeline: dense + BM25 dual recall -> Weighted RRF fusion -> Reranker -> top_k + track_stage metrics & provenance
scripts/
└── ingest_and_query_kb.py                # CLI tool to ingest the 3-source corpus into storage, run retrieval queries (with optional --max-cefr, --source-type, --embedder, --reranker), and print Mini-Eval Recall@5
tests/
└── test_phase1_retrieval.py              # Comprehensive deterministic offline unit & integration tests
```

---

## 3. Detailed Technical Contracts

### 3.1 Domain Models (`projects/tutor_agent/knowledge/models.py`)
- `CEFRLevel(str, Enum)`: `A1`, `A2`, `B1`, `B2`, `C1`, `C2`. Provide helper `cefr_to_rank(level: CEFRLevel) -> int` (`A1=1` .. `C2=6`) so `chunk.cefr_rank <= cefr_to_rank(max_cefr_level)` works cleanly in both local stores, Milvus scalar expressions (`cefr_rank <= 4`), and Elasticsearch range filters (`{"range": {"cefr_rank": {"lte": 4}}}`).
- `SourceType(str, Enum)`: `GRAMMAR_GUIDE = "grammar_guide"`, `SCENARIO_DIALOGUE = "scenario_dialogue"`, `SPEAKING_EXAM_BANK = "speaking_exam_bank"`.
- `KnowledgeDocument(BaseModel)`:
  - `doc_id: str`
  - `source_type: SourceType`
  - `title: str`
  - `cefr_level: CEFRLevel`
  - `grammar_tags: list[str]`
  - `topic_tags: list[str]`
  - `content_markdown: str` (structured Markdown with `##` sections such as rules, examples, dialogues, pitfalls)
  - `version_note: str = ""` (used for conflict/version disambiguation, e.g., British vs American or Band 6.0 vs Band 7.5+ advice)
- `KnowledgeChunk(BaseModel)`:
  - `chunk_id: str` (deterministic SHA-256 prefix of `f"{doc_id}:{section_path}:{chunk_index}"`)
  - `doc_id: str`
  - `source_type: SourceType`
  - `title: str`
  - `section_path: str` (e.g., `"常见错误辨析"` or `"Sample Exchange"`)
  - `cefr_level: CEFRLevel`
  - `cefr_rank: int`
  - `grammar_tags: list[str]`
  - `topic_tags: list[str]`
  - `raw_text: str` (section body without breadcrumb)
  - `indexed_text: str` (with prepended breadcrumb: `f"[{source_label} | CEFR {cefr_level.value} | {title} > {section_path}]\n{raw_text}"`)
  - `citation_label: str` (e.g., `f"{doc_id}#{section_path}"`)
- `RetrievalFilter(BaseModel)`:
  - `source_types: list[SourceType] | None = None`
  - `max_cefr_level: CEFRLevel | None = None`
  - `grammar_tags: list[str] | None = None` (any-match filter if specified, plus optional `boost_grammar_tags: list[str] | None = None` for soft RRF boost of learner weak points without dropping general chunks!)
- `RetrievedCandidate(BaseModel)`:
  - `chunk: KnowledgeChunk`
  - `dense_rank: int | None = None`
  - `dense_score: float | None = None`
  - `bm25_rank: int | None = None`
  - `bm25_score: float | None = None`
  - `rrf_score: float = 0.0`
  - `rerank_score: float | None = None`
  - `final_score: float = 0.0`

### 3.2 Authentic Seed Corpus (`data/samples/knowledge_corpus/*.jsonl`)
- Must be **genuinely educational, bilingual Chinese-explanation + English-examples content** (NOT placeholder lorem ipsum!).
- Total `>= 46` documents across the 3 JSONL files (`>= 16` grammar guides, `>= 14` scenario dialogues, `>= 16` speaking exam items), producing `>= 110` structured chunks when chunked.
- Include realistic English learning pain points:
  - Grammar: `present_perfect` (`have been to` vs `have gone to`, `since` vs `for`), `conditionals` (zero/1st/2nd/3rd/mixed), `subjunctive_mood` (`wish`, `if I were`), `relative_clauses` (`that` vs `which`, non-defining comma rules), `articles` (`a/an/the/zero`), `gerund_vs_infinitive` (`stop doing` vs `stop to do`, `remember doing` vs `remember to do`), `modals_deduction` (`must have done` vs `might have done`), `passive_voice`, `inversion` (`Never have I...`, `Not only...`), `countable_nouns` (`advice`, `information`, `equipment`), `subject_verb_agreement`, `participle_clauses`, `reported_speech`, `prepositions_time_place`, `comparatives_modifiers`, `cleft_sentences` (`It is ... that ...`).
  - Scenarios: job interview STAR answers, hotel overbooking complaint, airport missed connection, restaurant allergy inquiry, medical symptom description, workplace deadline negotiation, small talk at tech conference, returning defective electronics, apartment lease questions, academic presentation Q&A, coffee chat idioms, polite disagreement in meetings, phone call clarification, bank account inquiry.
  - Speaking Exam Bank: IELTS Part 1/2/3 topics across B1–C2, including at least **2 multi-document topic clusters** (e.g., AI & Education across Part 2 cue card + Part 3 analytical follow-up) and **2 explicit register/rule contrast pairs** (e.g., spoken contraction appropriateness in IELTS Speaking vs Academic Writing, and British vs American collective noun agreement `The team are` vs `The team is`) for later conflict-handling evaluation.

### 3.3 Structure-Aware Chunker (`projects/tutor_agent/knowledge/chunker.py`)
- Split `content_markdown` by `## ` / `### ` headings first.
- Preserve Markdown fenced blocks / bullet example pairs together where possible; only split a single section if its character length exceeds `max_chunk_chars` (default `550`), splitting on sentence boundaries (`\n\n`, `\n`, `. `, `。`, `！`, `？`) with `chunk_overlap` (default `64` chars).
- Always attach the breadcrumb prefix in `indexed_text` so isolated sections never lose their parent topic & CEFR level.

### 3.4 Bilingual Tokenizer (`projects/tutor_agent/retrieval/tokenizer.py`)
- Extract lowercase ASCII alphanumeric/apostrophe words (`[a-z0-9']+`) AND for contiguous CJK character runs (`[\u4e00-\u9fff]+`), emit both individual characters (or 2-char bigrams + single chars for length-1 runs; emitting CJK bigrams + unigrams gives high recall & precision on Chinese grammar terms like `"现在完成时"`, `"虚拟语气"`, `"定语从句"`).

### 3.5 Embedders (`projects/tutor_agent/retrieval/embedders.py`)
- `OpenAICompatibleEmbedder`:
  - Uses `OpenAI` sync client (accepting injectable `http_client` / `OpenAI` client for mock testing) calling `client.embeddings.create(model=self.model, input=batch)`.
  - **CRITICAL**: Enforce `batch_size: int = 10` (clamped `<= 10` by default for DashScope `text-embedding-v3` API limit!) and L2-normalize returned vectors (`numpy.float32`).
  - Wrap calls with `tenacity` bounded retry (same transient error policy as `LLMClientRouter`) and `track_stage`.
- `LocalHashNgramEmbedder`:
  - Deterministic, fast feature-hashing embedder (`dim=384`, L2-normalized `float32`) over bilingual tokens + character n-grams with signed murmur/blake2b hashing, requiring zero network or external weights.

### 3.6 Dual Stores (`vector_store.py` & `bm25_store.py`)
- `LocalNumpyVectorStore`:
  - Persists normalized `float32` matrix (`vectors.npz`) + `chunks.jsonl` inside `storage_dir / "milvus"`.
  - Applies exact `RetrievalFilter` (`source_types`, `max_cefr_level` via `cefr_rank`, `grammar_tags`) BEFORE top-k dot-product ranking so filtered searches still return full `top_k` valid results!
- `MilvusVectorStore`:
  - Wraps `pymilvus.MilvusClient(uri=uri)` (allowing injectable mock `MilvusClient` in unit tests).
  - Builds clean Milvus boolean filter expressions (`build_milvus_filter_expr(filters: RetrievalFilter) -> str`), e.g. `cefr_rank <= 3 and source_type in ["grammar_guide", "scenario_dialogue"]`.
- `LocalBM25Store`:
  - Uses `rank_bm25.BM25Okapi` over `bilingual_tokenize(chunk.indexed_text)`.
  - Persists chunks & tokenized corpus to `bm25_index.json` in `storage_dir / "milvus"`.
  - Applies `RetrievalFilter` before returning top-k positive/ranked BM25 candidates.
- `ElasticsearchBM25Store`:
  - Wraps official `elasticsearch.Elasticsearch` client (allowing injectable mock client in unit tests) and builds standard `bool` DSL query (`must` multi_match on `indexed_text` & `title^2`, `filter` terms/range on `source_type`, `cefr_rank`, `grammar_tags`).

### 3.7 Rerankers & Hybrid Pipeline (`reranker.py` & `hybrid_retriever.py`)
- `DashScopeGTEReranker`:
  - Sends POST to `https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank` with `Authorization: Bearer <api_key>` and payload:
    `{"model": "gte-rerank", "input": {"query": query, "documents": [c.chunk.indexed_text for c in candidates]}, "parameters": {"top_n": top_n, "return_documents": False}}`.
  - Parses `output.results` (`[{"index": i, "relevance_score": s}, ...]`).
  - Supports graceful fallback (`fallback_reranker: Reranker | None = LexicalOverlapReranker()`): if timeout/5xx occurs after bounded retry and `fallback_reranker` is configured, logs warning with `error_code` and degrades gracefully instead of crashing user Q&A!
- `LexicalOverlapReranker`:
  - Computes deterministic relevance combining exact phrase bonus + IDF-weighted bilingual token coverage + `rrf_score` tie-breaker.
- `HybridRetrievalPipeline`:
  - `retrieve(query: str, top_k: int = 5, dense_top_k: int = 15, bm25_top_k: int = 15, filters: RetrievalFilter | None = None) -> HybridRetrievalResponse`
  - Computes Weighted RRF (`rrf_k: int = 60`, `dense_weight: float = 1.0`, `bm25_weight: float = 1.0`, plus optional `weak_tag_boost: float = 0.15` multiplier when a chunk matches `filters.boost_grammar_tags`!).
  - Deduplicates by `chunk_id`, passes top fused candidates (default `rerank_pool_size = 15`) to `reranker`, sets `final_score`, and returns `HybridRetrievalResponse` containing `candidates: list[RetrievedCandidate]` and `stage_timings_ms: dict[str, float]`.

### 3.8 CLI & Mini-Benchmark (`scripts/ingest_and_query_kb.py`)
- Supports:
  - `--embedder {local,dashscope}` (default `local` if `--offline` or key missing, or explicit choice)
  - `--reranker {lexical,dashscope}`
  - `--query "..."` (optional custom query)
  - `--max-cefr {A1,A2,B1,B2,C1,C2}`
  - `--run-eval`: Runs a built-in 20-query bilingual mini-benchmark spanning all 3 knowledge sources (e.g., `"have been to 和 have gone to 有什么区别"`, `"stop doing vs stop to do"`, `"酒店超售怎么用英语投诉"`, `"IELTS Part 2 describe a mentor"`, `"Not only 倒装句怎么用"`, etc.) and prints `Recall@5` (target `>= 0.85`!) and stage latency summary!

### 3.9 Unit Tests (`tests/test_phase1_retrieval.py`)
- Verify seed corpus integrity (`>= 46` docs, all 3 `SourceType`s, valid `CEFRLevel`, `>= 110` chunks).
- Verify `StructuredKnowledgeChunker` keeps sections coherent, injects breadcrumbs, generates deterministic `chunk_id`s, and splits oversized sections safely on sentence boundaries with overlap.
- Verify bilingual tokenizer handles mixed English + Chinese phrases (`"现在完成时 present perfect"`).
- Verify `OpenAICompatibleEmbedder` batches requests at `<= 10` items per call (using mock client with 25 inputs -> asserts 3 batched API calls of 10, 10, 5!).
- Verify `LocalNumpyVectorStore` & `LocalBM25Store` persistence round-trip (`save` -> `load`) and strict `RetrievalFilter` enforcement (`max_cefr_level=CEFRLevel.B1` never leaks `B2/C1/C2` chunks!).
- Verify `MilvusVectorStore` filter expression builder & mock `MilvusClient` search call, and `ElasticsearchBM25Store` DSL query builder & mock `Elasticsearch` search call.
- Verify `DashScopeGTEReranker` request/response parsing AND graceful fallback to `LexicalOverlapReranker` on HTTP 503/timeout.
- Verify `HybridRetrievalPipeline` RRF fusion (a document matching BOTH dense and BM25 outranks single-channel matches), `boost_grammar_tags` weak-point boosting, and `Recall@5 >= 0.85` on the 20-query offline benchmark!

---

## 4. Acceptance Criteria
- `.venv/bin/pytest` passes 100% (all Phase 0 + Phase 1 tests).
- `.venv/bin/ruff check .` passes with 0 errors.
- `.venv/bin/python scripts/ingest_and_query_kb.py --embedder local --reranker lexical --run-eval` runs offline and achieves `Recall@5 >= 0.85`.
- Zero personal machine paths (`/Volumes/...` or `/Users/...`) in any repository file.
