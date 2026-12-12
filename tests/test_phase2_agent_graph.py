"""Phase 2 acceptance tests: deterministic providers, fake Redis, no live network."""

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import fakeredis
import httpx
import pytest
from langgraph.graph.state import CompiledStateGraph
from openai import APIConnectionError, AuthenticationError
from pydantic import ValidationError

from alix_common.json_utils import strip_json_fences
from alix_common.llm_client import LLMClientRouter
from alix_common.settings import AlixSettings
from projects.tutor_agent.graph import TutorAgentService, build_tutor_graph
from projects.tutor_agent.graph.nodes import REWRITE_RULES, TutorGraphNodes, should_rewrite_query
from projects.tutor_agent.knowledge import CEFRLevel, RetrievalFilter, SourceType
from projects.tutor_agent.memory import RedisTutorStore, create_redis_client
from projects.tutor_agent.profile import (
    ChatTurn,
    LearnerProfile,
    LessonReport,
    SessionStateRecord,
    build_adaptive_retrieval_filter,
    build_adaptive_system_prompt,
    generate_lesson_report,
)
from projects.tutor_agent.retrieval.hybrid_retriever import HybridRetrievalResponse
from projects.tutor_agent.tools import (
    ExpressionPolishInput,
    ToolExecutionResult,
    ToolExecutor,
    TopicSearchInput,
    TutorToolset,
    WeaknessDrillInput,
)
from projects.tutor_agent.tools.mcp_server import FastMCP, create_tutor_mcp_server
from scripts.run_tutor_demo import DEMO_MESSAGES, build_demo_pipeline

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda *args: pytest.fail("Unexpected live provider request"),
    )


@pytest.fixture(scope="module")
def pipeline():
    return build_demo_pipeline()


@pytest.fixture
def store():
    client = create_redis_client()
    yield RedisTutorStore(client, ttl_seconds=120)
    client.close()


@pytest.fixture
def toolset(pipeline):
    return TutorToolset(pipeline)


@pytest.fixture
def executor(toolset):
    return ToolExecutor(toolset, timeout_seconds=0.5)


def test_redis_settings_are_backward_compatible():
    settings = AlixSettings(_env_file=None)
    assert settings.alix_redis_url == "fakeredis://"
    assert settings.alix_session_ttl_seconds == 604800
    with pytest.raises(ValidationError):
        AlixSettings(_env_file=None, alix_session_ttl_seconds=0)


@pytest.mark.parametrize(
    "level,marker",
    [
        ("A1", "FOUNDATION"),
        ("A2", "FOUNDATION"),
        ("B1", "INTERMEDIATE"),
        ("B2", "INTERMEDIATE"),
        ("C1", "ADVANCED"),
        ("C2", "ADVANCED"),
    ],
)
def test_adaptive_templates_and_soft_weak_tag_boosts(level, marker):
    profile = LearnerProfile(learner_id="p", cefr_level=level, weak_grammar_tags=["articles"])
    filters = build_adaptive_retrieval_filter(profile, [SourceType.GRAMMAR_GUIDE])
    assert filters.max_cefr_level == level
    assert filters.source_types == [SourceType.GRAMMAR_GUIDE]
    assert filters.grammar_tags is None
    assert filters.boost_grammar_tags == ["articles"]
    filters.boost_grammar_tags.append("new_tag")
    assert profile.weak_grammar_tags == ["articles"]
    prompt = build_adaptive_system_prompt(profile)
    assert f"[{marker} TEMPLATE]" in prompt
    assert "articles" in prompt
    assert "[citation_label]" in prompt and "ONLY provided" in prompt
    assert "register or region" in prompt
    assert build_adaptive_retrieval_filter(profile, level_headroom=99).max_cefr_level == "C2"
    assert build_adaptive_retrieval_filter(profile, level_headroom=-99).max_cefr_level == "A1"


def test_store_round_trip_ttl_window_and_full_citation_history():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisTutorStore(client, ttl_seconds=30, max_turns=4)
    profile = store.get_or_create_profile("p", CEFRLevel.A2, ["articles"])
    profile.recent_mistakes.append("an university")
    store.save_profile(profile)
    assert store.get_or_create_profile("p", CEFRLevel.C2) == profile
    assert 0 < client.ttl("alix:profile:p") <= 30
    session = store.get_or_create_session("s", "p")
    for i in range(4):
        session.turns.extend(
            [
                ChatTurn(role="user", content=f"q{i}"),
                ChatTurn(
                    role="assistant",
                    content=f"a{i}",
                    citations=[f"doc#{i}"],
                    rewritten_query=f"canonical {i}",
                    tool_calls=["search_speaking_topics"],
                ),
            ]
        )
        session.citations_history.append(f"doc#{i}")
    store.save_session(session)
    loaded = store.get_or_create_session("s", "p")
    assert len(loaded.turns) == 4 and loaded.turns[0].content == "q2"
    assert loaded.turns[-1].rewritten_query == "canonical 3"
    assert loaded.turns[-1].tool_calls == ["search_speaking_topics"]
    assert loaded.citations_history == [f"doc#{i}" for i in range(4)]
    assert len(session.turns) == 8  # Saving must not mutate caller history.
    assert 0 < client.ttl("alix:session:s") <= 30
    with pytest.raises(ValueError, match="another learner"):
        store.get_or_create_session("s", "intruder")
    store.delete_session("s")
    assert store.get_or_create_session("s", "p").turns == []
    assert store.get_or_create_profile("p").recent_mistakes == ["an university"]


def test_real_redis_uses_official_client_without_connecting(monkeypatch):
    factory = MagicMock()
    monkeypatch.setattr("redis.Redis.from_url", factory)
    url = "redis://localhost:6379/0"
    assert create_redis_client(url) is factory.return_value
    factory.assert_called_once_with(url, decode_responses=True)
    for url in ("", "fakeredis://", "fakeredis://local"):
        assert isinstance(create_redis_client(url), fakeredis.FakeRedis)


def test_store_ttl_expiration():
    client = fakeredis.FakeRedis(decode_responses=True)
    store = RedisTutorStore(client, ttl_seconds=10)
    store.get_or_create_session("s", "p")
    client.expire("alix:session:s", 0)
    assert store.get_or_create_session("s", "p").turns == []
    assert client.ttl("alix:session:s") > 0


@pytest.mark.parametrize(
    "name,args,code",
    [
        ("polish_spoken_expression", {"learner_sentence": "  "}, "ValidationError"),
        ("search_speaking_topics", {"topic_keyword": "AI", "top_k": 9}, "ValidationError"),
        ("search_speaking_topics", {"topic_keyword": "AI", "top_k": True}, "ValidationError"),
        ("generate_weakness_drills", {"grammar_tag": "../invalid"}, "ValidationError"),
        ("search_speaking_topics", {"topic_keyword": "AI", "unexpected": 1}, "ValidationError"),
        ("search_speaking_topics", "{bad json", "ValidationError"),
        ("search_speaking_topics", "[]", "ValidationError"),
        ("search_speaking_topics", "null", "ValidationError"),
        ("nonexistent", {}, "UnknownToolError"),
    ],
)
def test_invalid_tool_inputs_are_not_executed_or_retried(executor, monkeypatch, name, args, code):
    for tool in ("search_speaking_topics", "polish_spoken_expression", "generate_weakness_drills"):
        monkeypatch.setattr(
            executor.toolset, tool, MagicMock(side_effect=AssertionError("executed"))
        )
    result = executor.execute(name, args)
    assert not result.ok and not result.degraded and result.error_code == code
    for tool in ("search_speaking_topics", "polish_spoken_expression", "generate_weakness_drills"):
        getattr(executor.toolset, tool).assert_not_called()


def test_tool_inputs_strip_whitespace_and_enforce_limits():
    assert TopicSearchInput(topic_keyword=" AI ").topic_keyword == "AI"
    assert ExpressionPolishInput(learner_sentence=" Hello ").learner_sentence == "Hello"
    assert WeaknessDrillInput(grammar_tag=" present_perfect ").grammar_tag == "present_perfect"
    for model, args in [
        (TopicSearchInput, {"topic_keyword": "x" * 121}),
        (ExpressionPolishInput, {"learner_sentence": "x" * 501}),
        (WeaknessDrillInput, {"grammar_tag": "UPPERCASE"}),
        (WeaknessDrillInput, {"grammar_tag": "present_perfect", "count": 6}),
    ]:
        with pytest.raises(ValidationError):
            model(**args)


def test_transient_tool_error_retries_and_recovers(executor, monkeypatch):
    original = executor.toolset.polish_spoken_expression
    method = MagicMock(
        side_effect=[
            APIConnectionError(request=httpx.Request("POST", "https://provider.invalid")),
            TimeoutError(),
            original(ExpressionPolishInput(learner_sentence="I have went home.")),
        ]
    )
    monkeypatch.setattr(executor.toolset, "polish_spoken_expression", method)
    result = executor.execute("polish_spoken_expression", {"learner_sentence": "I have went home."})
    assert method.call_count == 3
    assert result.ok and not result.degraded
    assert result.data["polished_sentence"] == "I have gone home."


@pytest.mark.parametrize("exception,attempts", [(TimeoutError(), 3), (RuntimeError(), 1)])
def test_exhausted_tool_failures_use_local_fallback(executor, monkeypatch, exception, attempts):
    method = MagicMock(side_effect=exception)
    monkeypatch.setattr(executor.toolset, "polish_spoken_expression", method)
    result = executor.execute("polish_spoken_expression", {"learner_sentence": "more better"})
    assert method.call_count == attempts
    assert result.ok and result.degraded and result.error_code == type(exception).__name__
    assert result.data["polished_sentence"] == "better"


def test_auth_failure_is_not_retried(toolset, monkeypatch):
    error = AuthenticationError(
        "bad credential",
        response=httpx.Response(401, request=httpx.Request("POST", "https://provider.invalid")),
        body=None,
    )
    method = MagicMock(side_effect=error)
    monkeypatch.setattr(toolset, "polish_spoken_expression", method)
    result = ToolExecutor(toolset).execute(
        "polish_spoken_expression", {"learner_sentence": "hello"}
    )
    assert method.call_count == 1 and result.ok and result.degraded


def test_timeout_budget_includes_worker_and_retries_and_fallback_is_independent(
    toolset, monkeypatch
):
    release = threading.Event()
    entered = threading.Event()

    def stalled(args):
        entered.set()
        release.wait(2)
        raise TimeoutError()

    monkeypatch.setattr(toolset, "polish_spoken_expression", stalled)
    monkeypatch.setattr(
        toolset.pipeline, "retrieve", MagicMock(side_effect=AssertionError("network"))
    )
    executor = ToolExecutor(toolset, timeout_seconds=0.03)
    start = time.monotonic()
    try:
        result = executor.execute("polish_spoken_expression", {"learner_sentence": "informations"})
        assert entered.is_set()
        assert time.monotonic() - start < 0.3
        assert result.ok and result.degraded and result.error_code == "TimeoutError"
        assert result.data["polished_sentence"] == "information"
    finally:
        release.set()


def test_openai_schemas_round_trip_and_have_closed_argument_objects(executor):
    schemas = json.loads(json.dumps(executor.openai_tool_schemas()))
    assert {t["function"]["name"] for t in schemas} == {
        "search_speaking_topics",
        "polish_spoken_expression",
        "generate_weakness_drills",
    }
    for tool in schemas:
        assert tool["type"] == "function"
        parameters = tool["function"]["parameters"]
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert parameters["required"]
        assert parameters["$defs"]["CEFRLevel"]["enum"] == [v.value for v in CEFRLevel]


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("I have went home.", "I have gone home."),
        ("some informations and advices", "some information and advice"),
        ("more better", "better"),
        ("discuss about AI", "discuss AI"),
        ("married with Jane", "married to Jane"),
        ("I look forward to see you.", "I look forward to seeing you."),
        ("She go home.", "She goes home."),
        ("I go home yesterday.", "I went home yesterday."),
        ("I very like discuss about AI informations.", "I really like discussing AI information."),
    ],
)
def test_offline_polishing_diagnoses_real_learner_errors(executor, sentence, expected):
    result = executor.execute("polish_spoken_expression", {"learner_sentence": sentence})
    assert result.ok and result.data["polished_sentence"] == expected
    assert result.data["corrections"]


def test_topic_and_drill_tools_obey_source_level_and_tag_constraints(executor, pipeline):
    result = executor.execute(
        "search_speaking_topics",
        {
            "topic_keyword": "hotel overbooking",
            "category": "scenario",
            "cefr_level": "B1",
        },
    )
    assert result.ok and result.data["topics"]
    labels = {c.citation_label: c for c in pipeline.vector_store.chunks}
    assert all(labels[c].source_type == SourceType.SCENARIO_DIALOGUE for c in result.citations)
    result = executor.execute(
        "generate_weakness_drills",
        {
            "grammar_tag": "present_perfect",
            "cefr_level": "B1",
            "count": 5,
        },
    )
    assert result.ok and len(result.data["drills"]) == 5
    assert result.citations
    assert all("present_perfect" in labels[c].grammar_tags for c in result.citations)
    assert all(labels[c].cefr_rank <= 3 for c in result.citations)
    unknown = executor.execute("generate_weakness_drills", {"grammar_tag": "unknown_grammar"})
    assert unknown.ok and not unknown.citations and not unknown.data["evidence_available"]


@pytest.mark.asyncio
async def test_official_mcp_registers_and_executes_all_tools(executor):
    server = create_tutor_mcp_server(executor)
    assert isinstance(server, FastMCP)
    names = {t.name for t in await server.list_tools()}
    assert names == {t["function"]["name"] for t in executor.openai_tool_schemas()}
    for name, args in [
        ("polish_spoken_expression", {"learner_sentence": "I have went home."}),
        ("search_speaking_topics", {"topic_keyword": "hotel"}),
        ("generate_weakness_drills", {"grammar_tag": "present_perfect"}),
        ("polish_spoken_expression", {"learner_sentence": "  "}),
    ]:
        response = await server.call_tool(name, args)
        # SDK v1 returns (content, structured); SDK v2 returns CallToolResult.
        if hasattr(response, "content"):
            blocks = response.content
        elif isinstance(response, tuple):
            blocks = response[0]
        else:
            blocks = response
        data = json.loads(next(block.text for block in blocks if hasattr(block, "text")))
        result = ToolExecutionResult.model_validate(data)
        assert result.tool_name == name
        if args.get("learner_sentence") == "  ":
            assert not result.ok and result.error_code == "ValidationError"
        else:
            assert result.ok


def test_compiled_graph_has_explicit_conditional_workflow(pipeline, store):
    graph = build_tutor_graph(pipeline, store)
    assert isinstance(graph, CompiledStateGraph)
    topology = graph.get_graph()
    assert {
        "load_context",
        "rewrite_query",
        "verify_evidence",
        "refuse_answer",
        "generate_answer",
        "persist_state",
    } <= set(topology.nodes)
    assert any(
        e.source == "retrieve" and e.target == "rewrite_query" and e.conditional
        for e in topology.edges
    )


def test_colloquial_rewrite_recovers_and_persists(pipeline, store):
    service = TutorAgentService(pipeline, store)
    response = service.chat(DEMO_MESSAGES[0], session_id="s", learner_id="p", request_id="trace")
    assert response.request_id == "trace" and response.rewrite_count == 1
    assert "have been to" in response.rewritten_query
    assert not response.refused
    assert any(c.startswith("grammar_present_perfect#") for c in response.citations)
    assert {"rewrite_query", "verify_evidence", "persist_state"} <= set(response.stage_timings_ms)
    record = store.get_or_create_session("s", "p")
    assert record.turns[-1].rewritten_query == response.rewritten_query
    assert record.citations_history == response.citations


def test_rewrite_recovers_an_initially_empty_recall(pipeline, store, monkeypatch):
    original, queries = pipeline.retrieve, []

    def retrieve(query, *args, **kwargs):
        queries.append(query)
        if len(queries) == 1:
            return HybridRetrievalResponse(candidates=[], stage_timings_ms={})
        return original(query, *args, **kwargs)

    monkeypatch.setattr(pipeline, "retrieve", retrieve)
    response = TutorAgentService(pipeline, store).chat(DEMO_MESSAGES[0])
    assert response.rewrite_count == 1 and not response.refused
    assert len(queries) == 2
    assert queries[0] != queries[1] and "have gone to" in queries[1]


def test_empty_recall_rewrites_at_most_once(pipeline, store, monkeypatch):
    method = MagicMock(return_value=HybridRetrievalResponse(candidates=[], stage_timings_ms={}))
    monkeypatch.setattr(pipeline, "retrieve", method)
    response = TutorAgentService(pipeline, store).chat("未知语言结构abcdef")
    assert response.rewrite_count == 1 and response.refused and response.citations == []
    # First pass + retry + headroom + strong unfiltered probe; no rewrite loop.
    assert method.call_count == 4


@pytest.mark.parametrize(
    "question,reason",
    [
        ("怎么做正宗红烧肉", "out_of_domain"),
        ("明天买哪只股票", "out_of_domain"),
        ("量子计算机的超导比特温度是多少", "insufficient_evidence"),
        ("帮我写Python编程作业", "out_of_domain"),
        ("明天的天气预报", "out_of_domain"),
        ("微积分求导", "out_of_domain"),
        ("感冒吃什么药", "out_of_domain"),
    ],
)
def test_out_of_scope_and_unverified_questions_refuse_without_citations(
    pipeline, store, question, reason
):
    response = TutorAgentService(pipeline, store).chat(question, session_id="s", learner_id="p")
    assert response.refused and response.citations == []
    assert response.evidence_reason == reason
    assert "已核验" in response.answer
    assert store.get_or_create_session("s", "p").turns[-1].refused
    assert store.get_or_create_profile("p").practiced_topics == []


def test_beginner_can_ask_about_c1_grammar_without_false_refusal(pipeline, store):
    store.get_or_create_profile("p", CEFRLevel.A2)
    response = TutorAgentService(pipeline, store).chat(
        "Not only 倒装句怎么用", session_id="s", learner_id="p"
    )
    assert not response.refused and response.rewrite_count == 1
    assert "FOUNDATION TEMPLATE" in response.answer
    assert any(c.startswith("grammar_inversion#") for c in response.citations)
    assert response.retrieval_note
    assert store.get_or_create_profile("p").cefr_level == "A2"


def test_multiturn_redis_continuity_report_and_refusal_preserves_anchor(pipeline, store):
    store.get_or_create_profile("p", CEFRLevel.B1, ["present_perfect"])
    service = TutorAgentService(pipeline, store)
    first = service.chat(DEMO_MESSAGES[0], session_id="s", learner_id="p")
    # A new facade demonstrates durable state rather than instance-local history.
    service = TutorAgentService(pipeline, store)
    second = service.chat(DEMO_MESSAGES[1], session_id="s", learner_id="p")
    assert "have been to" in second.standalone_query
    assert not second.refused and second.citations
    anchor = store.get_or_create_session("s", "p").active_topic
    service.chat(DEMO_MESSAGES[3], session_id="s", learner_id="p")
    record = store.get_or_create_session("s", "p")
    assert record.active_topic == anchor
    assert len(record.turns) == 6
    assert set(first.citations + second.citations) <= set(record.citations_history)
    report = service.generate_report("s", "p")
    assert isinstance(report, LessonReport) and report.turn_count == 3
    assert report.focus_weak_tags == ["present_perfect"]
    assert len(report.practice_checklist) >= 3
    assert any("present_perfect" in item for item in report.practice_checklist)
    assert all("B1" in item for item in report.practice_checklist)


def test_explicit_tool_triggers_all_three_capabilities(pipeline, store):
    service = TutorAgentService(pipeline, store)
    for message, tool in [
        (DEMO_MESSAGES[2], "polish_spoken_expression"),
        ("给我出几道现在完成时专项练习", "generate_weakness_drills"),
        ("帮我找几个关于hotel的雅思口语话题", "search_speaking_topics"),
    ]:
        response = service.chat(message)
        assert response.tool_results and response.tool_results[0].tool_name == tool
        assert response.tool_results[0].ok
    assert "really like" in service.chat(DEMO_MESSAGES[2]).answer


def test_citation_guard_strips_hallucinated_labels(pipeline, store):
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    router.chat_completion.return_value = "Use the past participle. [fake_doc#fake_sec]"
    service = TutorAgentService(pipeline, store, router=router, enable_llm_tool_calling=False)
    response = service.chat("have been to have gone to 现在完成时 present perfect")
    assert not response.refused
    assert "fake_doc" not in response.answer
    assert response.citations
    actual = {
        c.chunk.citation_label
        for c in pipeline.retrieve(
            "have been to have gone to 现在完成时 present perfect",
            filters=RetrievalFilter(max_cefr_level="B1"),
        ).candidates
    }
    assert set(response.citations) <= actual
    assert set(re.findall(r"\[([^\[\]]+#[^\[\]]+)\]", response.answer)) == set(response.citations)


def test_online_planner_passes_schemas_and_executes_function_calls(pipeline, store):
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    router._provider_config.return_value = ("https://provider.invalid", "fake-key", "fake-model")
    completion = router.get_sync_client.return_value.chat.completions.create
    completion.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="polish_spoken_expression",
                                arguments='{"learner_sentence":"I have went home."}',
                            )
                        )
                    ]
                )
            )
        ]
    )
    router.chat_completion.return_value = "not valid polish JSON"
    response = TutorAgentService(pipeline, store, router=router).chat(
        "Could you improve my sentence?"
    )
    assert response.tool_results[0].tool_name == "polish_spoken_expression"
    assert response.tool_results[0].degraded
    assert not response.refused
    assert completion.call_args.kwargs["tool_choice"] == "auto"
    assert len(completion.call_args.kwargs["tools"]) == 3


def test_configured_polish_uses_strict_json_and_malformed_output_degrades(pipeline):
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    router.chat_completion.return_value = json.dumps(
        {
            "polished_sentence": "I really enjoy discussing AI.",
            "explanation": "Natural spoken form.",
            "corrections": ["Use enjoy + ing"],
        }
    )
    executor = ToolExecutor(TutorToolset(pipeline, router))
    result = executor.execute("polish_spoken_expression", {"learner_sentence": "I very like AI."})
    assert result.ok and not result.degraded
    assert result.data["polished_sentence"] == "I really enjoy discussing AI."
    router.chat_completion.return_value = '{"polished_sentence": "unvalidated"}'
    result = executor.execute("polish_spoken_expression", {"learner_sentence": "I very like AI."})
    assert result.ok and result.degraded
    assert result.data["polished_sentence"] == "I really like AI."


@pytest.mark.parametrize(
    "envelope", ["{}", "```json\n{}\n```", "```\n{}\n```", " \n```JSON \r\n{}\r\n```\n "]
)
def test_json_fence_normalization_preserves_json_contents(envelope):
    raw = json.dumps({"message": "Keep literal ```json and ``` inside JSON strings."})
    assert strip_json_fences(envelope.format(raw)) == raw


@pytest.mark.parametrize(
    "raw",
    [
        '```python\n{"valid": true}\n```',
        'Here is your JSON:\n```json\n{"valid": true}\n```',
        '```json\n{"valid": true}',
    ],
)
def test_json_fence_normalization_does_not_extract_or_repair_arbitrary_output(raw):
    assert strip_json_fences(raw) == raw


@pytest.mark.parametrize(
    "envelope", ["```json\n{}\n```", "```\n{}\n```", " \n```JSON \r\n{}\r\n```\n "]
)
def test_configured_polish_accepts_fenced_json_without_degrading(pipeline, envelope):
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    payload = {
        "polished_sentence": "I really enjoy discussing AI.",
        "explanation": "Use a natural verb pattern.",
        "corrections": ["Use enjoy + ing"],
    }
    router.chat_completion.return_value = envelope.format(json.dumps(payload))
    result = ToolExecutor(TutorToolset(pipeline, router)).execute(
        "polish_spoken_expression", {"learner_sentence": "I very like AI."}
    )
    assert result.ok and not result.degraded and result.error_code is None
    assert result.data["polished_sentence"] == payload["polished_sentence"]
    assert result.data["corrections"] == payload["corrections"]
    router.chat_completion.assert_called_once()


def test_fenced_polish_still_validates_json_structure(pipeline):
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    router.chat_completion.return_value = '```json\n{"polished_sentence": "Incomplete"}\n```'
    result = ToolExecutor(TutorToolset(pipeline, router)).execute(
        "polish_spoken_expression", {"learner_sentence": "I have went home."}
    )
    assert result.ok and result.degraded and result.error_code == "ValidationError"
    assert result.data["polished_sentence"] == "I have gone home."
    router.chat_completion.assert_called_once()


@pytest.mark.parametrize(
    "envelope", ["{}", "```json\n{}\n```", "```\n{}\n```", " \n```JSON \r\n{}\r\n```\n "]
)
def test_report_accepts_fenced_json_and_natural_chinese_practice_names(envelope):
    profile = LearnerProfile(learner_id="p", weak_grammar_tags=["present_perfect"])
    session = SessionStateRecord(session_id="s", learner_id="p")
    payload = {
        "summary_markdown": "本课复习了现在完成时，以及 since 和 for 的区别。",
        "focus_weak_tags": ["present_perfect"],
        "practice_checklist": [
            "用现在完成时写三句真实经历，并朗读两遍。",
            "用 since 和 for 分别描述持续至今的学习经历。",
            "录制一段口语回答，检查过去分词并改正错误。",
        ],
    }
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    router.chat_completion.return_value = envelope.format(json.dumps(payload, ensure_ascii=False))
    report = generate_lesson_report(session, profile, router)
    assert report.summary_markdown == payload["summary_markdown"]
    assert report.practice_checklist == payload["practice_checklist"]
    assert report.focus_weak_tags == ["present_perfect"]
    router.chat_completion.assert_called_once()


@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"focus_weak_tags": ["invented_assessment"]},
        {"practice_checklist": ["练习现在完成时", "复习过去分词"]},
        {"practice_checklist": ["练习现在完成时", "复习过去分词", " "]},
    ],
)
def test_fenced_reports_retain_assessed_tag_and_checklist_validation(invalid_fields):
    profile = LearnerProfile(learner_id="p", weak_grammar_tags=["present_perfect"])
    session = SessionStateRecord(session_id="s", learner_id="p")
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    payload = {
        "summary_markdown": "Invalid report must fall back",
        "focus_weak_tags": ["present_perfect"],
        "practice_checklist": ["练习现在完成时", "复习过去分词", "录制口语回答"],
        **invalid_fields,
    }
    router.chat_completion.return_value = "```json\n" + json.dumps(payload) + "\n```"
    report = generate_lesson_report(session, profile, router)
    assert report.summary_markdown != payload["summary_markdown"]
    assert report.focus_weak_tags == ["present_perfect"]
    assert len(report.practice_checklist) >= 3 and all(report.practice_checklist)


def test_out_of_domain_nodes_skip_retrieval_and_route_past_rewrite(
    pipeline, store, executor, monkeypatch
):
    retrieve = MagicMock(side_effect=AssertionError("Retrieval must be skipped"))
    monkeypatch.setattr(pipeline, "retrieve", retrieve)
    nodes = TutorGraphNodes(pipeline, store, executor)
    state = {"user_message": DEMO_MESSAGES[3], "recall_empty_or_weak": True, "rewrite_count": 0}
    update = nodes.retrieve(state)
    assert update["retrieved_candidates"] == []
    assert not update["recall_empty_or_weak"]
    # Check routing independently, even if stale state says recall was weak.
    assert should_rewrite_query(state) == "verify_evidence"
    retrieve.assert_not_called()


@pytest.mark.parametrize("question", [DEMO_MESSAGES[3], "怎么做正宗红烧肉"])
def test_online_out_of_domain_refusal_makes_zero_llm_and_retrieval_calls(
    pipeline,
    store,
    monkeypatch,
    question,
):
    router = MagicMock(spec=LLMClientRouter)
    router.is_configured.return_value = True
    retrieve = MagicMock(side_effect=AssertionError("Retrieval must be skipped"))
    monkeypatch.setattr(pipeline, "retrieve", retrieve)
    service = TutorAgentService(pipeline, store, router=router)
    execute = MagicMock(side_effect=AssertionError("Tools must be skipped"))
    monkeypatch.setattr(service.tool_executor, "execute", execute)
    response = service.chat(question, session_id="s", learner_id="p")
    assert response.refused and response.citations == []
    assert response.evidence_reason == "out_of_domain"
    assert response.rewrite_count == 0 and response.rewritten_query is None
    assert "rewrite_query" not in response.stage_timings_ms
    router.chat_completion.assert_not_called()
    router.get_sync_client.assert_not_called()
    retrieve.assert_not_called()
    execute.assert_not_called()
    session = store.get_or_create_session("s", "p")
    assert len(session.turns) == 2 and session.turns[-1].refused
    assert session.turns[-1].citations == []


def test_tool_retry_policy_makes_three_http_requests_without_nested_router_retries(pipeline):
    requests = []

    def fail(request):
        requests.append(request)
        return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})

    transport = httpx.Client(transport=httpx.MockTransport(fail))
    router = LLMClientRouter(
        AlixSettings(_env_file=None, dashscope_api_key="mock-key"), http_client=transport
    )
    try:
        result = ToolExecutor(TutorToolset(pipeline, router)).execute(
            "polish_spoken_expression", {"learner_sentence": "I have went home."}
        )
        assert result.ok and result.degraded
        assert len(requests) == 3
        assert result.error_code == "InternalServerError"
    finally:
        router.close()
        transport.close()


@pytest.mark.asyncio
async def test_mcp_uses_executor_retry_and_fallback(executor, monkeypatch):
    method = MagicMock(side_effect=TimeoutError())
    monkeypatch.setattr(executor.toolset, "polish_spoken_expression", method)
    result = await create_tutor_mcp_server(executor).call_tool(
        "polish_spoken_expression", {"learner_sentence": "I have went home."}
    )
    if hasattr(result, "content"):
        blocks = result.content
    else:
        blocks = result[0] if isinstance(result, tuple) else result
    data = json.loads(next(b.text for b in blocks if hasattr(b, "text")))
    assert method.call_count == 3
    assert data["ok"] and data["degraded"] and data["error_code"] == "TimeoutError"


@pytest.mark.parametrize("score", [0.01, 0.99])
def test_noise_and_weak_scores_cannot_substitute_for_evidence(pipeline, store, monkeypatch, score):
    unrelated = (
        pipeline.retrieve("present perfect").candidates[0].model_copy(update={"final_score": score})
    )
    monkeypatch.setattr(
        pipeline,
        "retrieve",
        MagicMock(
            return_value=HybridRetrievalResponse(
                candidates=[unrelated],
                stage_timings_ms={},
            )
        ),
    )
    response = TutorAgentService(pipeline, store).chat("量子计算机的超导比特温度是多少")
    assert response.refused and not response.citations
    assert response.evidence_reason == "insufficient_evidence"
    assert response.rewrite_count == 1


@pytest.mark.parametrize(
    "level,marker", [("A1", "FOUNDATION"), ("B2", "INTERMEDIATE"), ("C2", "ADVANCED")]
)
def test_offline_generation_keeps_learner_template_after_retrieval_widening(
    pipeline, store, level, marker
):
    store.get_or_create_profile("p", CEFRLevel(level), ["present_perfect"])
    response = TutorAgentService(pipeline, store).chat(
        "have been to have gone to 现在完成时 present perfect", learner_id="p"
    )
    assert not response.refused and response.citations
    assert f"[{marker} TEMPLATE]" in response.answer


@pytest.mark.parametrize("mode", ["offline", "unconfigured", "malformed", "failure", "valid"])
def test_reports_always_produce_valid_targeted_practice(mode):
    session = SessionStateRecord(
        session_id="s",
        learner_id="p",
        active_topic="articles",
        turns=[ChatTurn(role="user", content="a or an?")],
        citations_history=["doc#rule"],
    )
    profile = LearnerProfile(learner_id="p", cefr_level="A1", weak_grammar_tags=["articles"])
    router = None
    if mode != "offline":
        router = MagicMock(spec=LLMClientRouter)
        router.is_configured.return_value = mode != "unconfigured"
        router.chat_completion.return_value = "not JSON"
        if mode == "failure":
            router.chat_completion.side_effect = RuntimeError("provider down")
        if mode == "valid":
            router.chat_completion.return_value = json.dumps(
                {
                    "summary_markdown": "A1 articles review",
                    "focus_weak_tags": ["articles"],
                    "practice_checklist": [
                        "A1 articles: say a cat",
                        "A1 articles: say an apple",
                        "A1 articles: record two short sentences",
                    ],
                }
            )
    report = generate_lesson_report(session, profile, router)
    assert report.covered_citations == ["doc#rule"]
    assert report.turn_count == 1 and report.cefr_level == "A1"
    assert len(report.practice_checklist) >= 3
    assert report.focus_weak_tags == ["articles"]
    if mode == "valid":
        assert report.summary_markdown == "A1 articles review"


def test_rewrite_dictionary_contains_required_bilingual_concepts(pipeline, store, executor):
    nodes = TutorGraphNodes(pipeline, store, executor)
    for question, expected in [
        ("去过和去了没回", "have been to"),
        ("假设过去没做后悔", "wish had done"),
        ("飞机晚点没赶上下一班", "missed connection"),
        ("定语从句加不加逗号", "non-defining relative clauses"),
    ]:
        update = nodes.rewrite_query({"standalone_query": question, "rewrite_count": 0})
        assert expected in update["active_query"] and update["rewrite_count"] == 1
    assert len(REWRITE_RULES) >= 10


def test_cli_offline_report_isolated_from_dotenv_and_parent_credentials(tmp_path):
    (tmp_path / ".env").write_text(
        "ALIX_REQUIRE_MOUNTED_VOLUME=true\nALIX_REDIS_URL=redis://invalid:1/0\n"
        "DASHSCOPE_API_KEY=dotenv-must-never-be-used\n",
        encoding="utf-8",
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("ALIX_", "DASHSCOPE_", "DEEPSEEK_", "VLLM_"))
    }
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_tutor_demo.py"), "--offline", "--generate-report"],
        cwd=tmp_path,
        env={**env, "ALIX_REQUIRE_MOUNTED_VOLUME": "false", "ALIX_LOG_LEVEL": "WARNING"},
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert all(f"Turn {i}" in result.stdout for i in range(1, 5))
    assert '"rewrite_count": 1' in result.stdout
    assert '"refused": true' in result.stdout
    assert "LessonReport" in result.stdout
    assert "dotenv-must-never-be-used" not in result.stdout + result.stderr
    assert not (tmp_path / "storage").exists()


def test_cli_custom_message_cefr_and_session_options(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_tutor_demo.py"),
            "--offline",
            "--cefr",
            "A2",
            "--session-id",
            "custom",
            "--message",
            "Not only 倒装句怎么用",
            "--generate-report",
        ],
        cwd=tmp_path,
        env={**os.environ, "ALIX_REQUIRE_MOUNTED_VOLUME": "false"},
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "FOUNDATION TEMPLATE" in result.stdout
    assert '"session_id": "custom"' in result.stdout
    assert '"cefr_level": "A2"' in result.stdout
