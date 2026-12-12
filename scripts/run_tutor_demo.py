"""Run a four-turn tutor lesson or expose its tools through the official MCP SDK."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import setup_logging
from alix_common.settings import AlixSettings
from projects.tutor_agent.graph import TutorAgentService
from projects.tutor_agent.knowledge import CEFRLevel, StructuredKnowledgeChunker, load_corpus
from projects.tutor_agent.memory import RedisTutorStore, create_redis_client
from projects.tutor_agent.retrieval import (
    HybridRetrievalPipeline,
    LexicalOverlapReranker,
    LocalBM25Store,
    LocalHashNgramEmbedder,
    LocalNumpyVectorStore,
)
from projects.tutor_agent.tools import ToolExecutor, TutorToolset

DEMO_MESSAGES = (
    "我老分不清去过某地回来了和去了还没回来英语咋说",
    "那 since 和 for 在这个时态里怎么搭配？",
    "帮我润色这句口语：I very like discuss about AI informations with my classmates.",
    "顺便问一下明天A股新能源板块买哪只股票能涨停？",
)


def build_demo_pipeline() -> HybridRetrievalPipeline:
    """Index the bundled seed corpus in memory; no storage or network side effects."""
    chunks = StructuredKnowledgeChunker().chunk_documents(load_corpus())
    embedder = LocalHashNgramEmbedder()
    vectors, lexical = LocalNumpyVectorStore(Path(".")), LocalBM25Store(Path("."))
    vectors.add(chunks, embedder.embed_documents([c.indexed_text for c in chunks]))
    lexical.add(chunks)
    return HybridRetrievalPipeline(
        embedder, vectors, lexical, LexicalOverlapReranker(), max_chunks_per_doc=2
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Zero network, ignore .env")
    parser.add_argument("--provider", choices=[p.value for p in LLMProvider], default="dashscope")
    parser.add_argument("--message", action="append", help="Custom turn; repeat for multiple turns")
    parser.add_argument("--session-id", default="demo-session")
    parser.add_argument("--learner-id", default="demo-learner")
    parser.add_argument("--cefr", choices=[c.value for c in CEFRLevel], default="B1")
    parser.add_argument("--weak-grammar-tag", action="append")
    parser.add_argument("--redis-url", help="Override Redis URL; offline always uses fakeredis")
    parser.add_argument("--generate-report", action="store_true")
    parser.add_argument("--mcp", action="store_true", help="Serve validated tools over MCP stdio")
    args = parser.parse_args(argv)
    # Offline explicitly ignores even a populated root .env. No disk initialization
    # is necessary: all retrieval and Redis data are in process in this mode.
    settings = AlixSettings(_env_file=None) if args.offline else AlixSettings()
    setup_logging(settings.alix_log_level, settings.alix_log_json)
    provider = LLMProvider(args.provider)
    router = None if args.offline else LLMClientRouter(settings)
    client = create_redis_client(
        "fakeredis://" if args.offline else (args.redis_url or settings.alix_redis_url)
    )
    try:
        pipeline = build_demo_pipeline()
        store = RedisTutorStore(client, ttl_seconds=settings.alix_session_ttl_seconds)
        executor = ToolExecutor(TutorToolset(pipeline, router, provider))
        if args.mcp:
            from projects.tutor_agent.tools.mcp_server import create_tutor_mcp_server

            create_tutor_mcp_server(executor).run(transport="stdio")
            return 0
        store.get_or_create_profile(
            args.learner_id, CEFRLevel(args.cefr), args.weak_grammar_tag or ["present_perfect"]
        )
        service = TutorAgentService(pipeline, store, executor, router, provider)
        for i, message in enumerate(args.message or DEMO_MESSAGES, 1):
            response = service.chat(message, session_id=args.session_id, learner_id=args.learner_id)
            print(f"\nTurn {i} | {message}")
            print(response.model_dump_json(indent=2))
        if args.generate_report:
            print("\nLessonReport")
            print(
                json.dumps(
                    service.generate_report(args.session_id, args.learner_id).model_dump(
                        mode="json"
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        return 0
    finally:
        client.close()
        if router is not None:
            router.close()


if __name__ == "__main__":
    raise SystemExit(main())
