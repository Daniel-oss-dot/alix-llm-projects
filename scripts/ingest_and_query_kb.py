"""Ingest bilingual tutor knowledge and query/evaluate hybrid retrieval (offline by default)."""

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import httpx
from openai import OpenAIError

from alix_common.logging import request_context, setup_logging
from alix_common.settings import AlixSettings
from projects.tutor_agent.knowledge import (
    CEFRLevel,
    RetrievalFilter,
    SourceType,
    StructuredKnowledgeChunker,
    export_corpus,
    load_corpus,
)
from projects.tutor_agent.knowledge.corpus_loader import SEED_CORPUS_DIR
from projects.tutor_agent.retrieval import (
    DashScopeGTEReranker,
    HybridRetrievalPipeline,
    LexicalOverlapReranker,
    LocalBM25Store,
    LocalHashNgramEmbedder,
    LocalNumpyVectorStore,
    OpenAICompatibleEmbedder,
)


@dataclass(frozen=True)
class EvalQuery:
    query: str
    relevant_doc_ids: frozenset[str]


# Fixed before evaluating; multi-document questions require all relevant documents.
MINI_BENCHMARK = (
    EvalQuery(
        "have been to 和 have gone to 有什么区别，since 和 for 怎么选",
        frozenset({"grammar_present_perfect"}),
    ),
    EvalQuery(
        "stop doing vs stop to do; remember doing vs remember to do", frozenset({"grammar_gerund"})
    ),
    EvalQuery("混合条件句如何表示过去原因和现在结果", frozenset({"grammar_conditionals"})),
    EvalQuery("wish 虚拟语气如何表达过去的遗憾", frozenset({"grammar_wish"})),
    EvalQuery("非限定性定语从句 which 和 that 的逗号规则", frozenset({"grammar_relative"})),
    EvalQuery("a university 和 an hour 冠词为什么不同", frozenset({"grammar_articles"})),
    EvalQuery("must have done 和 might have done 推测强弱", frozenset({"grammar_modals"})),
    EvalQuery("advice information equipment 可数吗", frozenset({"grammar_uncountable"})),
    EvalQuery("Not only 倒装句怎么用，did 后面是什么形式", frozenset({"grammar_inversion"})),
    EvalQuery("酒店超售怎么用英语投诉并要求安排替代房间", frozenset({"scenario_hotel"})),
    EvalQuery("餐厅花生过敏怎么询问配料和共用餐具", frozenset({"scenario_allergy"})),
    EvalQuery(
        "My incoming flight was delayed and I missed my connection. How do I ask for rebooking?",
        frozenset({"scenario_airport"}),
    ),
    EvalQuery("如何协商职场截止日期，先交摘要再交附件", frozenset({"scenario_deadline"})),
    EvalQuery(
        "Job interview STAR answer about a tight deadline", frozenset({"scenario_interview"})
    ),
    EvalQuery("电话听不清 fifteen or fifty 怎么复述确认", frozenset({"scenario_phone"})),
    EvalQuery(
        "IELTS Part 2 describe a mentor who helped you develop a skill",
        frozenset({"exam_p2_mentor"}),
    ),
    EvalQuery(
        "IELTS AI education: a learning tool cue card and how AI changes teachers' roles",
        frozenset({"exam_p2_ai_tool", "exam_p3_ai_education"}),
    ),
    EvalQuery(
        "IELTS environmental action: reducing waste personal experience and government responsibility",
        frozenset({"exam_p2_environment", "exam_p3_environment"}),
    ),
    EvalQuery(
        "IELTS contractions: Speaking versus Academic Writing 缩写语域区别",
        frozenset({"exam_register_speaking", "exam_register_writing"}),
    ),
    EvalQuery(
        "British vs American collective nouns: The team are or The team is 英美集合名词",
        frozenset({"exam_collective_british", "exam_collective_american"}),
    ),
)


def run_mini_eval(pipeline: HybridRetrievalPipeline) -> dict:
    recalls, results = [], []
    timings = defaultdict(list)
    for case in MINI_BENCHMARK:
        response = pipeline.retrieve(case.query, top_k=5)
        retrieved = {c.chunk.doc_id for c in response.candidates}
        recall = len(retrieved & case.relevant_doc_ids) / len(case.relevant_doc_ids)
        recalls.append(recall)
        results.append(
            {
                "query": case.query,
                "recall_at_5": recall,
                "expected": sorted(case.relevant_doc_ids),
                "retrieved": sorted(retrieved),
            }
        )
        for stage, elapsed in response.stage_timings_ms.items():
            timings[stage].append(elapsed)
    return {
        "recall_at_5": mean(recalls),
        "query_count": len(recalls),
        "results": results,
        "mean_stage_timings_ms": {
            stage: round(mean(values), 3) for stage, values in timings.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=["local", "dashscope"])
    parser.add_argument("--reranker", choices=["lexical", "dashscope"], default="lexical")
    parser.add_argument("--reranker-model", default="gte-rerank")
    parser.add_argument("--offline", action="store_true", help="Forbid all provider requests")
    parser.add_argument("--query")
    parser.add_argument("--max-cefr", choices=[v.value for v in CEFRLevel])
    parser.add_argument("--source-type", choices=[v.value for v in SourceType], action="append")
    parser.add_argument("--grammar-tag", action="append")
    parser.add_argument("--boost-grammar-tag", action="append")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--storage-dir", type=Path, help="Override ALIX_STORAGE_DIR")
    parser.add_argument("--corpus-dir", type=Path, default=SEED_CORPUS_DIR)
    parser.add_argument(
        "--run-eval", action="store_true", help="Unfiltered fixed 20-query Recall@5"
    )
    args = parser.parse_args(argv)
    if args.offline and (args.embedder == "dashscope" or args.reranker == "dashscope"):
        parser.error("--offline cannot be combined with a DashScope adapter")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    resources = []
    try:
        overrides = {"alix_storage_dir": args.storage_dir} if args.storage_dir is not None else {}
        settings = AlixSettings(**overrides)
        key = settings.dashscope_api_key.get_secret_value() if settings.dashscope_api_key else ""
        embedder_choice = args.embedder or (
            "local" if args.offline or not key.strip() else "dashscope"
        )
        if (embedder_choice == "dashscope" or args.reranker == "dashscope") and not key.strip():
            parser.error("DASHSCOPE_API_KEY is required for the selected cloud adapter")
        settings.ensure_storage_ready()
        setup_logging(settings.alix_log_level, settings.alix_log_json)
        documents = load_corpus(args.corpus_dir)
        export_corpus(settings.datasets_dir, args.corpus_dir)
        chunks = StructuredKnowledgeChunker().chunk_documents(documents)
        embedder = (
            LocalHashNgramEmbedder()
            if embedder_choice == "local"
            else OpenAICompatibleEmbedder(
                api_key=key,
                base_url=settings.dashscope_base_url,
                model=settings.dashscope_embedding_model,
            )
        )
        if hasattr(embedder, "close"):
            resources.append(embedder)
        reranker = (
            LexicalOverlapReranker()
            if args.reranker == "lexical"
            else DashScopeGTEReranker(key, model=args.reranker_model)
        )
        if hasattr(reranker, "close"):
            resources.append(reranker)
        vectors, lexical = (
            LocalNumpyVectorStore(settings.storage_dir),
            LocalBM25Store(settings.storage_dir),
        )
        with request_context():
            vectors.add(chunks, embedder.embed_documents([c.indexed_text for c in chunks]))
            lexical.add(chunks)
            vectors.save()
            lexical.save()
            # Ingestion manifest binds local artifacts to their embedding configuration.
            (settings.milvus_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "embedder": embedder_choice,
                        "model": getattr(embedder, "model", "local-hash-ngram-v1"),
                        "dimension": vectors.vectors.shape[1],
                        "documents": len(documents),
                        "chunks": len(chunks),
                    }
                ),
                encoding="utf-8",
            )
            pipeline = HybridRetrievalPipeline(embedder, vectors, lexical, reranker)
            print(
                f"Ingested {len(documents)} documents / {len(chunks)} chunks; embedder={embedder_choice}"
            )
            if args.query:
                filters = RetrievalFilter(
                    source_types=args.source_type,
                    max_cefr_level=args.max_cefr,
                    grammar_tags=args.grammar_tag,
                    boost_grammar_tags=args.boost_grammar_tag,
                )
                response = pipeline.retrieve(args.query, args.top_k, filters=filters)
                for rank, candidate in enumerate(response.candidates, 1):
                    chunk = candidate.chunk
                    print(
                        f"\n{rank}. [{chunk.citation_label}] CEFR {chunk.cefr_level.value} "
                        f"score={candidate.final_score:.4f}"
                    )
                    print(chunk.indexed_text)
                print("Stage latency (ms): " + json.dumps(response.stage_timings_ms))
            if args.run_eval:
                report = run_mini_eval(pipeline)
                print(
                    f"Recall@5: {report['recall_at_5']:.3f} ({report['query_count']} queries; macro document recall)"
                )
                print("Mean stage latency (ms): " + json.dumps(report["mean_stage_timings_ms"]))
                for row in report["results"]:
                    if row["recall_at_5"] < 1:
                        print("Miss: " + json.dumps(row, ensure_ascii=False))
                return 0 if report["recall_at_5"] >= 0.85 else 1
        return 0
    except (OSError, ValueError, RuntimeError, OpenAIError, httpx.HTTPError) as exc:
        # Provider/validation errors may echo secrets or input; show a safe type only.
        print(f"Knowledge ingestion/retrieval failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    finally:
        for resource in resources:
            resource.close()


if __name__ == "__main__":
    raise SystemExit(main())
