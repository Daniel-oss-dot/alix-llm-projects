"""Deterministic Phase 1 contracts: no daemons, credentials, downloads or network."""

import hashlib
import json
import logging
import os
import subprocess
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
from openai import AuthenticationError, InternalServerError
from tenacity import wait_none

from projects.tutor_agent.knowledge import (
    CEFRLevel,
    KnowledgeChunk,
    KnowledgeDocument,
    RetrievalFilter,
    RetrievedCandidate,
    SourceType,
    StructuredKnowledgeChunker,
    cefr_to_rank,
    export_corpus,
    load_corpus,
)
from projects.tutor_agent.retrieval import (
    DashScopeGTEReranker,
    ElasticsearchBM25Store,
    HuggingFaceBGEEmbedder,
    HuggingFaceBGEReranker,
    HybridRetrievalPipeline,
    LexicalOverlapReranker,
    LocalBM25Store,
    LocalHashNgramEmbedder,
    LocalNumpyVectorStore,
    MilvusVectorStore,
    OpenAICompatibleEmbedder,
    embedders,
    reranker,
)
from projects.tutor_agent.retrieval.bm25_store import build_elasticsearch_query
from projects.tutor_agent.retrieval.tokenizer import bilingual_tokenize
from projects.tutor_agent.retrieval.vector_store import build_milvus_filter_expr
from scripts.ingest_and_query_kb import MINI_BENCHMARK, main, run_mini_eval

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    for name in tuple(os.environ):
        if name.startswith(("ALIX_", "DASHSCOPE_", "DEEPSEEK_", "VLLM_")) or name == "HF_HOME":
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALIX_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("ALIX_REQUIRE_MOUNTED_VOLUME", "false")
    monkeypatch.setattr(embedders, "wait_exponential", lambda **kwargs: wait_none())
    monkeypatch.setattr(reranker, "wait_exponential", lambda **kwargs: wait_none())
    # Every HTTP test must explicitly inject its own mock transport.
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda *args: pytest.fail("Unexpected live HTTP request"),
    )


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def chunks(corpus):
    return StructuredKnowledgeChunker().chunk_documents(corpus)


def document(text, **overrides):
    return KnowledgeDocument(
        doc_id="test",
        source_type="grammar_guide",
        title="测试 Topic",
        cefr_level="B1",
        grammar_tags=["present_perfect"],
        topic_tags=["study"],
        content_markdown=text,
        **overrides,
    )


def test_corpus_integrity_and_pedagogical_coverage(corpus, chunks):
    counts = Counter(d.source_type for d in corpus)
    assert counts[SourceType.GRAMMAR_GUIDE] >= 16
    assert counts[SourceType.SCENARIO_DIALOGUE] >= 14
    assert counts[SourceType.SPEAKING_EXAM_BANK] >= 16
    assert len(chunks) >= 110
    assert len({d.doc_id for d in corpus}) == len(corpus)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {d.cefr_level for d in corpus} == set(CEFRLevel)
    required = {
        "present_perfect",
        "conditionals",
        "subjunctive_mood",
        "relative_clauses",
        "articles",
        "gerund_vs_infinitive",
        "modals_deduction",
        "passive_voice",
        "inversion",
        "countable_nouns",
        "subject_verb_agreement",
        "participle_clauses",
        "reported_speech",
        "prepositions_time_place",
        "comparatives_modifiers",
        "cleft_sentences",
    }
    assert required <= {t for d in corpus for t in d.grammar_tags}
    for d in corpus:
        assert len(d.content_markdown) >= 400
        assert d.content_markdown.count("## ") >= 3
        assert any("\u4e00" <= char <= "\u9fff" for char in d.content_markdown)
        assert any(char.isascii() and char.isalpha() for char in d.content_markdown)
        assert isinstance(d.cefr_level, CEFRLevel)
    ids = {d.doc_id for d in corpus}
    assert all(case.relevant_doc_ids <= ids for case in MINI_BENCHMARK)
    assert len(MINI_BENCHMARK) == 20
    assert sum(len(case.relevant_doc_ids) > 1 for case in MINI_BENCHMARK) >= 4


def test_cefr_rank_and_inconsistent_model(chunks):
    assert [cefr_to_rank(level) for level in CEFRLevel] == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="cefr_rank"):
        KnowledgeChunk.model_validate({**chunks[0].model_dump(), "cefr_rank": 6})


def test_corpus_jsonl_markdown_export_and_errors(tmp_path):
    source = tmp_path / "seed"
    source.mkdir()
    d = document("## Rules\nA useful rule.\n\n## Examples\nI have finished.")
    metadata = d.model_dump(mode="json", exclude={"content_markdown"})
    (source / "one.md").write_text("---\n" + json.dumps(metadata) + "\n---\n" + d.content_markdown)
    assert load_corpus(source) == [d]
    destination = export_corpus(tmp_path / "datasets", source)
    assert load_corpus(destination) == [d]
    assert export_corpus(destination.parent, destination) == destination
    (source / "two.jsonl").write_text(d.model_dump_json() + "\n")
    with pytest.raises(ValueError, match="Duplicate doc_id"):
        load_corpus(source)
    (source / "two.jsonl").write_text('{"doc_id": "broken"}\n')
    with pytest.raises(ValueError, match="Invalid corpus file"):
        load_corpus(source)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no documents"):
        load_corpus(empty)


def test_markdown_requires_metadata(tmp_path):
    path = tmp_path / "invalid.md"
    path.write_text("## Rules\nNo metadata")
    with pytest.raises(ValueError, match="front matter"):
        load_corpus(path)


def test_heading_hierarchy_breadcrumbs_and_stable_ids():
    d = document(
        "Introduction.\n## Rules\nHave + participle.\n### Examples\n- I have been there.\n- She has gone home.\n## Practice\nTry it."
    )
    chunker = StructuredKnowledgeChunker()
    chunks = chunker.chunk_document(d)
    assert chunks == chunker.chunk_document(d)
    assert [c.section_path for c in chunks] == [
        "Introduction",
        "Rules",
        "Rules > Examples",
        "Practice",
    ]
    example = chunks[2]
    assert example.indexed_text.startswith(
        "[grammar_guide | CEFR B1 | 测试 Topic > Rules > Examples]\n"
    )
    assert example.citation_label == "test#Rules > Examples"
    assert example.chunk_id == hashlib.sha256(b"test:Rules > Examples:2").hexdigest()[:24]
    assert "I have been there" in example.raw_text and "She has gone home" in example.raw_text
    assert "[grammar_guide" not in example.raw_text


def test_oversize_sentence_boundaries_and_whole_sentence_overlap():
    sentences = [f"Sentence {i} is complete." for i in range(12)]
    chunks = StructuredKnowledgeChunker(90, 30).chunk_document(
        document("## Long\n" + " ".join(sentences))
    )
    assert len(chunks) > 2
    assert all(c.raw_text.endswith(".") and len(c.raw_text) <= 90 for c in chunks)
    for before, after in pairwise(chunks):
        assert before.raw_text.split("\n\n")[-1] == after.raw_text.split("\n\n")[0]
    assert all(any(sentence in c.raw_text for c in chunks) for sentence in sentences)
    chinese = StructuredKnowledgeChunker(20, 0).chunk_document(
        document("## 中文\n" + "这是完整的句子。" * 8)
    )
    assert all(c.raw_text.endswith("。") for c in chinese)


def test_fences_lists_and_dialogues_are_atomic_even_if_over_budget():
    fence = "```text\n## Not a heading\n" + "fenced content\n" * 8 + "```"
    dialogue = "Guest: I need a room.\nClerk: We are fully booked.\nGuest: Could you check again?"
    pair = "- Rule: use for with duration.\n- Example: I have lived here for six years."
    d = document(f"## Rules\n{fence}\n\n{dialogue}\n\n{pair}\n\nA final sentence.")
    chunks = StructuredKnowledgeChunker(65, 10).chunk_document(d)
    for atomic in (fence, dialogue, pair):
        assert sum(atomic in c.raw_text for c in chunks) == 1
    assert all(c.section_path == "Rules" for c in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (20, -1), (20, 20)])
def test_chunker_rejects_invalid_limits(size, overlap):
    with pytest.raises(ValueError):
        StructuredKnowledgeChunker(size, overlap)


def test_bilingual_tokenizer():
    tokens = bilingual_tokenize("现在完成时 present PERFECT, I've studied 2026! 中")
    assert {
        "现",
        "在",
        "完",
        "成",
        "时",
        "现在",
        "完成",
        "成时",
        "present",
        "perfect",
        "i've",
        "2026",
        "中",
    } <= set(tokens)
    assert "perfect," not in tokens
    assert bilingual_tokenize(" ") == []


def test_hash_embeddings_normalization_determinism_and_empty():
    embedder = LocalHashNgramEmbedder()
    texts = ["现在完成时 present perfect", "book a hotel", "", "现在完成时 present perfect"]
    vectors = embedder.embed_documents(texts)
    assert vectors.shape == (4, 384) and vectors.dtype == np.float32
    np.testing.assert_array_equal(vectors[0], vectors[3])
    np.testing.assert_array_equal(vectors, LocalHashNgramEmbedder().embed_documents(texts))
    np.testing.assert_allclose(np.linalg.norm(vectors[[0, 1, 3]], axis=1), 1, atol=1e-6)
    assert np.count_nonzero(vectors[2]) == 0
    assert embedder.embed_documents([]).shape == (0, 384)
    np.testing.assert_array_equal(embedder.embed_query(texts[0]), vectors[0])
    assert vectors[0] @ vectors[3] > vectors[0] @ vectors[1]


@pytest.mark.parametrize("batch_size", [10, 100])
def test_openai_batch_limit_response_order_and_normalization(batch_size):
    batches = []
    client = MagicMock()

    def create(model, input):
        batches.append(input)
        assert model == "test-embedding"
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=i, embedding=[3.0, 4.0]) for i in reversed(range(len(input)))
            ]
        )

    client.embeddings.create.side_effect = create
    embedder = OpenAICompatibleEmbedder(
        client=client, model="test-embedding", batch_size=batch_size
    )
    result = embedder.embed_documents([f"text {i}" for i in range(25)])
    assert [len(b) for b in batches] == [10, 10, 5]
    np.testing.assert_allclose(result, np.tile([0.6, 0.8], (25, 1)), atol=1e-6)
    assert result.dtype == np.float32
    assert embedder.embed_documents([]).shape == (0, 0)
    embedder.close()
    client.close.assert_not_called()
    with pytest.raises(ValueError):
        OpenAICompatibleEmbedder(client=client, batch_size=0)


@pytest.mark.parametrize(
    "status,attempts,exception", [(503, 3, InternalServerError), (401, 1, AuthenticationError)]
)
def test_embedding_http_retry_policy(status, attempts, exception):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, json={"error": {"message": "test"}})

    client = httpx.Client(transport=httpx.MockTransport(handle))
    embedder = OpenAICompatibleEmbedder(api_key="mock", http_client=client)
    with pytest.raises(exception):
        embedder.embed_query("test")
    assert len(calls) == attempts
    embedder.close()
    assert client.is_closed


def test_embedding_http_payload_and_response_indices():
    def handle(request):
        body = json.loads(request.content)
        assert body["input"] == ["test"]
        assert body["model"] == "text-embedding-v3"
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0, 0.0], "object": "embedding"}],
                "model": "text-embedding-v3",
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    embedder = OpenAICompatibleEmbedder(
        api_key="mock", http_client=httpx.Client(transport=httpx.MockTransport(handle))
    )
    np.testing.assert_array_equal(embedder.embed_query("test"), [1, 0])
    embedder.close()
    bad = MagicMock()
    bad.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(index=4, embedding=[1])]
    )
    with pytest.raises(ValueError, match="indices"):
        OpenAICompatibleEmbedder(client=bad).embed_query("test")


def test_local_stores_roundtrip_upsert_and_prefilter(tmp_path, chunks):
    embedder = LocalHashNgramEmbedder()
    vectors = embedder.embed_documents([c.indexed_text for c in chunks])
    dense = LocalNumpyVectorStore(tmp_path)
    lexical = LocalBM25Store(tmp_path)
    dense.add(chunks, vectors)
    lexical.add(chunks)
    dense.add(chunks[:1], vectors[:1])
    lexical.add(chunks[:1])
    assert len(dense.chunks) == len(lexical.chunks) == len(chunks)
    dense.save()
    lexical.save()
    reloaded_dense = LocalNumpyVectorStore(tmp_path).load()
    reloaded_lexical = LocalBM25Store(tmp_path).load()
    filters = RetrievalFilter(
        max_cefr_level="B1", source_types=["grammar_guide"], grammar_tags=["present_perfect"]
    )
    query = "present perfect have been to"
    dense_results = dense.search(embedder.embed_query(query), 5, filters)
    lexical_results = lexical.search(query, 5, filters)
    assert dense_results and lexical_results
    assert dense_results == reloaded_dense.search(embedder.embed_query(query), 5, filters)
    assert lexical_results == reloaded_lexical.search(query, 5, filters)
    assert all(filters.matches(c.chunk) for c in dense_results + lexical_results)
    assert all(c.chunk.cefr_rank <= 3 for c in dense_results + lexical_results)
    # Matching items deep in the unfiltered ranking must still fill the requested budget.
    allowed = RetrievalFilter(max_cefr_level="B1")
    assert (
        len(dense.search(embedder.embed_query("Never have I Not only inversion"), 25, allowed))
        == 25
    )
    assert len(lexical.search("CEFR", 25, allowed)) == 25
    for constraint in (
        RetrievalFilter(source_types=[]),
        RetrievalFilter(grammar_tags=[]),
        RetrievalFilter(grammar_tags=["does_not_exist"]),
    ):
        assert dense.search(embedder.embed_query(query), 5, constraint) == []
        assert lexical.search(query, 5, constraint) == []
    assert dense.search(embedder.embed_query(query), 0) == []
    assert lexical.search("", 5) == []
    with pytest.raises(ValueError, match="dimension"):
        dense.search(np.ones(2))


def test_persistence_detects_corruption_and_empty_indexes(tmp_path, chunks):
    dense = LocalNumpyVectorStore(tmp_path)
    lexical = LocalBM25Store(tmp_path)
    dense.save()
    lexical.save()
    assert LocalNumpyVectorStore(tmp_path).load().search(np.zeros(2)) == []
    assert LocalBM25Store(tmp_path).load().search("test") == []
    with pytest.raises(ValueError):
        dense.add(chunks[:2], np.zeros((1, 4)))
    with pytest.raises(ValueError):
        dense.add(chunks[:1], np.array([[float("nan")]]))
    lexical.add(chunks[:2])
    lexical.save()
    payload = json.loads(lexical.path.read_text())
    payload["tokens"] = []
    lexical.path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="mismatch"):
        lexical.load()


def test_server_filter_builders_escape_strings():
    filters = RetrievalFilter(
        max_cefr_level="B1",
        source_types=["grammar_guide", "scenario_dialogue"],
        grammar_tags=['a"b', "present_perfect"],
    )
    expr = build_milvus_filter_expr(filters)
    assert "cefr_rank <= 3" in expr
    assert 'source_type in ["grammar_guide", "scenario_dialogue"]' in expr
    assert 'json_contains_any(grammar_tags, ["a\\"b", "present_perfect"])' in expr
    assert build_milvus_filter_expr(None) == ""
    query = build_elasticsearch_query("have been", filters)["bool"]
    assert query["must"][0]["multi_match"]["fields"] == ["indexed_text", "title^2"]
    assert {"range": {"cefr_rank": {"lte": 3}}} in query["filter"]
    assert {"terms": {"grammar_tags": ['a"b', "present_perfect"]}} in query["filter"]
    assert build_elasticsearch_query("test")["bool"]["filter"] == []


def test_milvus_adapter_ingestion_search_and_postfilter(chunks):
    client = MagicMock()
    client.has_collection.return_value = False
    store = MilvusVectorStore(client=client)
    store.add(chunks[:2], np.array([[3.0, 4.0], [1.0, 0.0]]))
    assert client.create_collection.call_args.kwargs["dimension"] == 2
    assert client.create_collection.call_args.kwargs["primary_field_name"] == "chunk_id"
    data = client.upsert.call_args.kwargs["data"]
    np.testing.assert_allclose(data[0]["vector"], [0.6, 0.8])
    assert data[0]["source_type"] == chunks[0].source_type.value
    client.search.return_value = [[{"entity": chunks[0].model_dump(mode="json"), "distance": 0.9}]]
    filters = RetrievalFilter(max_cefr_level="C2", grammar_tags=chunks[0].grammar_tags)
    results = store.search(np.array([3.0, 4.0]), 7, filters)
    options = client.search.call_args.kwargs
    assert options["filter"] == build_milvus_filter_expr(filters)
    assert options["limit"] == 7
    np.testing.assert_allclose(options["data"], [[0.6, 0.8]])
    assert results[0].chunk == chunks[0] and results[0].dense_score == 0.9
    assert store.search(np.array([1.0, 0.0]), filters=RetrievalFilter(source_types=[])) == []
    assert store.search(np.array([1.0, 0.0]), 0) == []
    store.close()
    client.close.assert_called_once()


def test_elasticsearch_adapter_ingestion_search_and_errors(chunks):
    client = MagicMock()
    client.indices.exists.return_value = False
    client.bulk.return_value = {"errors": False}
    store = ElasticsearchBM25Store(client=client)
    store.add(chunks[:2])
    mappings = client.indices.create.call_args.kwargs["mappings"]["properties"]
    assert mappings["grammar_tags"]["type"] == "keyword"
    assert mappings["indexed_text"]["similarity"] == "BM25"
    assert len(client.bulk.call_args.kwargs["operations"]) == 4
    client.search.return_value = {
        "hits": {"hits": [{"_source": chunks[0].model_dump(mode="json"), "_score": 2.3}]}
    }
    filters = RetrievalFilter(max_cefr_level="C2")
    result = store.search("test", 3, filters)
    assert result[0].chunk == chunks[0] and result[0].bm25_score == 2.3
    assert client.search.call_args.kwargs["query"] == build_elasticsearch_query("test", filters)
    assert client.search.call_args.kwargs["size"] == 3
    assert store.search("test", filters=RetrievalFilter(source_types=[])) == []
    assert store.search("", 3) == []
    client.bulk.return_value = {"errors": True}
    with pytest.raises(RuntimeError, match="bulk indexing failed"):
        store.add(chunks[:1])
    store.close()
    client.close.assert_called_once()


def test_dashscope_reranker_payload_mapping_and_no_input_mutation(chunks):
    candidates = [RetrievedCandidate(chunk=c, rrf_score=0.02) for c in chunks[:3]]
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.6},
                    ]
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handle))
    model = DashScopeGTEReranker("mock-key", http_client=client)
    results = model.rerank("test query", candidates, 2)
    assert [c.chunk for c in results] == [chunks[2], chunks[0]]
    assert [c.final_score for c in results] == [0.9, 0.6]
    assert all(c.rerank_score is None for c in candidates)
    assert requests[0].headers["authorization"] == "Bearer mock-key"
    assert str(requests[0].url) == DashScopeGTEReranker.endpoint
    assert json.loads(requests[0].content) == {
        "model": "gte-rerank",
        "input": {"query": "test query", "documents": [c.indexed_text for c in chunks[:3]]},
        "parameters": {"top_n": 2, "return_documents": False},
    }
    model.close()
    assert not client.is_closed  # injected HTTP client remains caller-owned
    client.close()


@pytest.mark.parametrize("failure", ["503", "timeout", "429"])
def test_dashscope_retry_and_graceful_fallback(chunks, caplog, failure):
    calls = []

    def handle(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("mock", request=request)
        return httpx.Response(int(failure), json={"error": "mock"})

    candidates = [RetrievedCandidate(chunk=c) for c in chunks[:5]]
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model = DashScopeGTEReranker("mock-key", http_client=client)
        with caplog.at_level(logging.WARNING):
            result = model.rerank("冠词 articles", candidates, 3)
        assert result == LexicalOverlapReranker().rerank("冠词 articles", candidates, 3)
        assert len(calls) == 3
        assert any(
            getattr(r, "error_code", None) in {"HTTPStatusError", "ReadTimeout"}
            for r in caplog.records
        )
        model.fallback_reranker = None
        with pytest.raises(httpx.HTTPError):
            model.rerank("test", candidates)
        assert len(calls) == 6


def test_reranker_bad_request_fails_without_retry_or_fallback(chunks):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(401, json={})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        model = DashScopeGTEReranker("mock", http_client=client)
        with pytest.raises(httpx.HTTPStatusError):
            model.rerank("test", [RetrievedCandidate(chunk=chunks[0])])
        assert len(calls) == 1
        assert model.rerank("test", []) == []


def test_reranker_malformed_response_is_not_silently_masked(chunks):
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200, json={"output": {"results": [{"index": 99, "relevance_score": 0.8}]}}
                )
            )
        ) as client,
        pytest.raises(ValueError, match="Invalid reranker"),
    ):
        DashScopeGTEReranker("mock", http_client=client).rerank(
            "test", [RetrievedCandidate(chunk=chunks[0])]
        )


def test_lexical_relevance_phrase_idf_and_ties(chunks):
    selected = [c for c in chunks if c.doc_id in {"grammar_gerund", "scenario_bank"}]
    candidates = [RetrievedCandidate(chunk=c, rrf_score=0.03) for c in selected]
    reranked = LexicalOverlapReranker().rerank("stop to do", candidates, 5)
    assert reranked[0].chunk.doc_id == "grammar_gerund"
    assert all(c.rerank_score is not None for c in reranked)
    assert LexicalOverlapReranker().rerank("", [], 5) == []
    a = RetrievedCandidate(chunk=chunks[0], rrf_score=0.01)
    b = RetrievedCandidate(chunk=chunks[0], rrf_score=0.03)
    assert LexicalOverlapReranker().rerank("unmatched_token", [a, b], 1)[0].rrf_score == 0.03


def test_huggingface_adapters_are_lazy_and_use_loaded_models(chunks):
    embedder = HuggingFaceBGEEmbedder()
    rerank_model = HuggingFaceBGEReranker()
    assert embedder._model is None and rerank_model._model is None
    embedder._model = MagicMock()
    embedder._model.encode.return_value = np.array([[3.0, 4.0]])
    np.testing.assert_allclose(embedder.embed_query("test"), [0.6, 0.8])
    rerank_model._model = MagicMock()
    rerank_model._model.predict.return_value = np.array([0.2, 0.8])
    result = rerank_model.rerank("test", [RetrievedCandidate(chunk=c) for c in chunks[:2]], 1)
    assert result[0].chunk == chunks[1] and result[0].rerank_score == 0.8


def test_rrf_dual_channel_deduplication_weights_boost_and_provenance(chunks):
    a, b, c = chunks[:3]
    vector, lexical = MagicMock(), MagicMock()
    vector.search.return_value = [
        RetrievedCandidate(chunk=a, dense_score=0.95),
        RetrievedCandidate(chunk=b, dense_score=0.8),
    ]
    lexical.search.return_value = [
        RetrievedCandidate(chunk=c, bm25_score=10),
        RetrievedCandidate(chunk=b, bm25_score=9),
    ]
    pipeline = HybridRetrievalPipeline(LocalHashNgramEmbedder(), vector, lexical)
    response = pipeline.retrieve("test", 3)
    winner = response.candidates[0]
    assert winner.chunk == b
    assert winner.dense_rank == 2 and winner.bm25_rank == 2
    assert winner.rrf_score == pytest.approx(2 / 62)
    assert winner.final_score == winner.rrf_score
    assert winner.dense_score == 0.8 and winner.bm25_score == 9
    assert {"embedding", "dense", "bm25", "fusion", "total"} == set(response.stage_timings_ms)
    assert all(value >= 0 for value in response.stage_timings_ms.values())
    assert vector.search.call_args.args[1] == 15
    # Single-channel tie: a weak tag changes rank without filtering out other chunks.
    weak = c.model_copy(update={"grammar_tags": ["weak_point"]})
    vector.search.return_value = [RetrievedCandidate(chunk=a), RetrievedCandidate(chunk=weak)]
    lexical.search.return_value = []
    filters = RetrievalFilter(boost_grammar_tags=["weak_point"])
    response = pipeline.retrieve("test", 3, filters=filters)
    assert response.candidates[0].chunk == weak
    assert len(response.candidates) == 2
    assert response.candidates[0].rrf_score == pytest.approx(1.15 / 62)
    # A duplicate in the same channel must not add another reciprocal rank contribution.
    vector.search.return_value = [RetrievedCandidate(chunk=a), RetrievedCandidate(chunk=a)]
    assert pipeline.retrieve("test").candidates[0].rrf_score == pytest.approx(1 / 61)
    assert pipeline.retrieve("  ").candidates == []
    assert pipeline.retrieve("test", 0).candidates == []
    pipeline.dense_weight = 0
    assert pipeline.retrieve("test").candidates[0].rrf_score == 0


def test_rerank_pool_budget_and_filters_are_forwarded(chunks):
    dense, lexical, model = MagicMock(), MagicMock(), MagicMock()
    dense.search.return_value = [RetrievedCandidate(chunk=c) for c in chunks[:25]]
    lexical.search.return_value = []
    model.rerank.side_effect = lambda query, candidates, top_n: candidates[:top_n]
    pipeline = HybridRetrievalPipeline(
        LocalHashNgramEmbedder(), dense, lexical, model, rerank_pool_size=8
    )
    filters = RetrievalFilter(max_cefr_level="C2")
    response = pipeline.retrieve("query", 5, 25, 18, filters)
    assert len(model.rerank.call_args.args[1]) == 8
    assert dense.search.call_args.args[1:] == (25, filters)
    assert lexical.search.call_args.args == ("query", 18, filters)
    assert len(response.candidates) == 5 and "rerank" in response.stage_timings_ms


def test_full_offline_benchmark_and_filtered_pipeline(tmp_path, chunks):
    embedder = LocalHashNgramEmbedder()
    dense, lexical = LocalNumpyVectorStore(tmp_path), LocalBM25Store(tmp_path)
    dense.add(chunks, embedder.embed_documents([c.indexed_text for c in chunks]))
    lexical.add(chunks)
    pipeline = HybridRetrievalPipeline(embedder, dense, lexical, LexicalOverlapReranker())
    report = run_mini_eval(pipeline)
    assert report["query_count"] == 20
    assert report["recall_at_5"] >= 0.85, report["results"]
    assert report["mean_stage_timings_ms"]["total"] > 0
    filters = RetrievalFilter(
        max_cefr_level="B1", source_types=["grammar_guide"], grammar_tags=["present_perfect"]
    )
    response = pipeline.retrieve("have been to 和 have gone to", filters=filters)
    assert response.candidates
    assert all(filters.matches(c.chunk) for c in response.candidates)
    assert all(c.chunk.doc_id == "grammar_present_perfect" for c in response.candidates)


def test_eval_counts_all_relevant_documents_not_only_one_hit(chunks):
    fake = MagicMock()
    case = next(q for q in MINI_BENCHMARK if len(q.relevant_doc_ids) == 2)
    only_one = next(c for c in chunks if c.doc_id in case.relevant_doc_ids)
    fake.retrieve.return_value = SimpleNamespace(
        candidates=[RetrievedCandidate(chunk=only_one)], stage_timings_ms={}
    )
    report = run_mini_eval(fake)
    row = next(r for r in report["results"] if r["query"] == case.query)
    assert row["recall_at_5"] == 0.5


def test_cli_subprocess_offline_isolated_from_root_dotenv(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/ingest_and_query_kb.py"),
            "--embedder",
            "local",
            "--reranker",
            "lexical",
            "--offline",
            "--run-eval",
            "--query",
            "have been to",
            "--max-cefr",
            "B1",
            "--source-type",
            "grammar_guide",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "ALIX_STORAGE_DIR": str(tmp_path / "cli-storage"),
            "ALIX_REQUIRE_MOUNTED_VOLUME": "false",
            "ALIX_LOG_LEVEL": "WARNING",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "46 documents / 184 chunks" in result.stdout
    assert "Recall@5: 1.000" in result.stdout
    assert "grammar_present_perfect#" in result.stdout
    assert (tmp_path / "cli-storage/milvus/vectors.npz").is_file()
    assert (tmp_path / "cli-storage/datasets/knowledge_corpus/grammar_guides.jsonl").is_file()


def test_cli_offline_conflict_and_missing_key(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--offline", "--embedder", "dashscope"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["--embedder", "dashscope"])
    assert exc.value.code == 2
    assert "DASHSCOPE_API_KEY is required" in capsys.readouterr().err


def test_cli_invalid_configuration_does_not_echo_secrets(monkeypatch, capsys):
    monkeypatch.setenv("ALIX_LOG_JSON", "private-invalid-setting")
    assert main(["--offline"]) == 1
    assert "private-invalid-setting" not in capsys.readouterr().err


def test_small_bm25_corpus_retains_nonpositive_ranked_matches(tmp_path, chunks):
    store = LocalBM25Store(tmp_path)
    store.add(chunks[:1])
    results = store.search("have been")
    assert len(results) == 1 and results[0].chunk == chunks[0]
    assert store.search("no_matching_word_at_all") == []
    store.save()
    assert LocalBM25Store(tmp_path).load().search("have been") == results


def test_empty_allowlists_build_valid_always_false_milvus_filter():
    assert build_milvus_filter_expr(RetrievalFilter(source_types=[])) == "cefr_rank < 0"
    assert build_milvus_filter_expr(RetrievalFilter(grammar_tags=[])) == "cefr_rank < 0"


def test_embeddings_timeout_retry_then_recover():
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) < 3:
            raise httpx.ReadTimeout("test", request=request)
        return httpx.Response(
            200,
            json={
                "data": [{"index": 0, "embedding": [1.0, 0.0], "object": "embedding"}],
                "model": "test",
                "object": "list",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    embedder = OpenAICompatibleEmbedder(
        api_key="mock", http_client=httpx.Client(transport=httpx.MockTransport(handle))
    )
    try:
        np.testing.assert_array_equal(embedder.embed_query("test"), [1, 0])
        assert len(calls) == 3
    finally:
        embedder.close()
