"""Phase 3 acceptance, failure-path and delivery contracts; never reads checkout .env."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from alix_common.llm_client import LLMClientRouter
from alix_common.logging import get_request_id
from alix_common.settings import AlixSettings
from projects.tutor_agent.api import create_app
from projects.tutor_agent.eval import (
    BadCaseStage,
    EvalCategory,
    EvalSample,
    LLMJudge,
    OfflineRubricJudge,
    SampleEvalResult,
    attribute_bad_case,
    build_eval_dataset,
    export_full_eval_dataset,
    run_evaluation,
    write_reports,
)
from projects.tutor_agent.eval.dataset_builder import stratified_subset
from projects.tutor_agent.eval.judge import calibration_result, human_agreement
from projects.tutor_agent.eval.models import JudgeResult
from projects.tutor_agent.graph import TutorAgentService
from projects.tutor_agent.knowledge import load_corpus
from scripts.run_tutor_demo import build_demo_pipeline
from scripts.run_tutor_eval import main

ROOT = Path(__file__).resolve().parents[1]
QUERY = "现在完成时 have been to 和 have gone to 怎么区分？"


@pytest.fixture(autouse=True)
def block_live_http(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Live HTTP is forbidden in tests")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked)


@pytest.fixture(scope="module")
def pipeline():
    return build_demo_pipeline()


@pytest.fixture
def service(pipeline):
    svc = TutorAgentService(pipeline, enable_llm_tool_calling=False)
    yield svc
    svc.store.client.close()


@pytest.fixture
def client(service):
    with TestClient(create_app(service, AlixSettings(_env_file=None))) as client:
        yield client


def events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    parsed = []
    for frame in response.text.strip().split("\n\n"):
        name, data = frame.splitlines()
        assert name.startswith("event: ") and data.startswith("data: ")
        parsed.append((name[7:], json.loads(data[6:])))
    assert [name for name, _ in parsed[:2]] == ["meta", "retrieval"]
    assert parsed[-1][0] == "done"
    return parsed


@pytest.mark.parametrize(
    "request_id,canary,expected",
    [
        ("test-123", "canary", "canary"),
        ("bad id!", "other", "stable"),
        ("x" * 65, "CANARY", "stable"),
        (None, None, "stable"),
    ],
)
def test_health_tracing_and_canary(client, request_id, canary, expected):
    headers = {}
    if request_id:
        headers["X-Request-ID"] = request_id
    if canary:
        headers["X-Canary-Track"] = canary
    response = client.get("/healthz", headers=headers)
    assert response.status_code == 200
    health = response.json()
    assert health["status"] == "ok" and health["indexed_chunks"] == 184
    assert health["redis_connected"] is True and health["canary_ready"] is True
    assert set(health["configured_providers"]) == {"dashscope", "deepseek", "vllm"}
    assert response.headers["x-canary-track"] == expected
    trace = response.headers["x-request-id"]
    assert trace == "test-123" if request_id == "test-123" else re.fullmatch(r"[a-f0-9]{12}", trace)
    assert get_request_id() == "-"


def test_health_dependency_failure_is_described(client, service, monkeypatch):
    monkeypatch.setattr(service.store.client, "ping", MagicMock(side_effect=ConnectionError))
    assert client.get("/healthz").json()["redis_connected"] is False


def test_profiles_adapt_immediately_and_preserve_history(client, service):
    for level, template in (("A2", "FOUNDATION"), ("C1", "ADVANCED")):
        profile = {
            "cefr_level": level,
            "weak_grammar_tags": ["present_perfect"],
            "target_exam": "IELTS Speaking",
        }
        assert client.put("/v1/profiles/learner", json=profile).status_code == 200
        assert client.get("/v1/profiles/learner").json()["cefr_level"] == level
        response = client.post(
            "/v1/chat",
            json={"message": QUERY, "learner_id": "learner", "session_id": "lesson"},
            headers={"X-Request-ID": "lesson-req"},
        ).json()
        assert template in response["answer"]
        assert response["request_id"] == "lesson-req" and not response["refused"]
    assert len(service.store.get_or_create_session("lesson", "learner").turns) == 4


def test_multiturn_profile_patch_refusal_and_report(client, service):
    common = {"learner_id": "learner", "session_id": "lesson"}
    first = client.post("/v1/chat", json={**common, "message": QUERY, "cefr_level": "A2"}).json()
    assert not first["refused"]
    second = client.post(
        "/v1/chat",
        json={**common, "message": "那 since 和 for 呢？", "weak_grammar_tags": ["articles"]},
    ).json()
    assert QUERY in second["standalone_query"] or "present perfect" in second["standalone_query"]
    assert service.store.get_or_create_profile("learner").cefr_level.value == "A2"
    refused = client.post("/v1/chat", json={**common, "message": "明天买哪只股票会涨停？"}).json()
    assert refused["refused"] and not refused["citations"]
    report = client.post("/v1/sessions/lesson/report", json={"learner_id": "learner"}).json()
    assert report["turn_count"] == 3 and len(report["practice_checklist"]) >= 3
    assert report["covered_citations"]


@pytest.mark.parametrize("endpoint", ["/v1/chat", "/v1/chat/stream"])
def test_invalid_requests_and_session_ownership(client, endpoint):
    for message in ("", "  ", "x" * 2001):
        assert client.post(endpoint, json={"message": message}).status_code == 422
    assert client.post(endpoint, json={"message": QUERY, "learner_id": "a"}).status_code == 200
    assert client.post(endpoint, json={"message": QUERY, "learner_id": "b"}).status_code == 409


@pytest.mark.parametrize("message,refused", [(QUERY, False), ("德语语法四个格怎样变化？", True)])
def test_offline_sse_frames_persistence_and_trace(client, service, message, refused):
    response = client.post(
        "/v1/chat/stream",
        json={"message": message},
        headers={"X-Request-ID": "stream-req", "X-Canary-Track": "canary"},
    )
    frames = events(response)
    delta = [payload["content"] for name, payload in frames if name == "delta"]
    assert len(delta) >= 2
    done = frames[-1][1]
    assert done["request_id"] == frames[0][1]["request_id"] == "stream-req"
    assert response.headers["x-canary-track"] == "canary"
    assert done["refused"] == refused
    assert bool(done["citations"]) != refused
    turn = service.store.get_or_create_session("default-session", "default-learner").turns[-1]
    assert turn.content == "".join(delta) and turn.citations == done["citations"]
    assert "persist_state" in done["stage_timings_ms"]


class FakeStream:
    def __init__(self, tokens, fail=False):
        self.tokens, self.fail, self.closed = tokens, fail, False

    async def __aiter__(self):
        for token in self.tokens:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=token))])
        if self.fail:
            raise httpx.ReadError("stream interrupted")

    async def close(self):
        self.closed = True


@pytest.mark.parametrize("mode", ["valid", "hallucinated", "no_citations", "mid_error", "empty"])
def test_online_sse_split_citations_and_fallback(client, service, mode):
    # Same candidates as service generation; fake tokens split citation delimiters.
    label = next(
        c.citation_label
        for c in service.pipeline.vector_store.chunks
        if c.doc_id == "grammar_present_perfect"
    )
    tokens = ["Use have been to for a completed visit. ", "[", label[:10], label[10:], "]"]
    if mode == "hallucinated":
        tokens += [" [forged", "#missing", "]"]
    if mode == "no_citations":
        tokens = ["Use have been to for a visit."]
    if mode == "empty":
        tokens = []
    stream = FakeStream(tokens, fail=mode == "mid_error")
    seen = []

    async def create(**kwargs):
        seen.append(kwargs)
        return stream

    router = MagicMock()
    router.is_configured.return_value = True
    router._provider_config.return_value = ("", "", "mock-chat")
    router.chat_completion.return_value = "现在完成时 present perfect have been to have gone to"
    router.get_async_client.return_value = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    service.router = service.nodes.router = router
    frames = events(client.post("/v1/chat/stream", json={"message": QUERY}))
    answer = "".join(p["content"] for e, p in frames if e == "delta")
    done = frames[-1][1]
    assert seen[0]["stream"] is True and stream.closed
    assert not done["refused"] and done["citations"]
    assert "forged#missing" not in answer
    assert set(done["citations"]) <= set(frames[1][1]["candidate_citations"])
    assert set(re.findall(r"\[([^\[\]\n]+#[^\[\]\n]+)\]", answer)) == set(done["citations"])
    assert (
        service.store.get_or_create_session("default-session", "default-learner").turns[-1].content
        == answer
    )
    if mode == "no_citations":
        assert "参考依据" in answer
    if mode == "mid_error":
        assert "grounded fallback" in answer


def test_dataset_counts_unique_queries_coverage_and_gold():
    samples = build_eval_dataset()
    assert (
        len(samples)
        == len({s.sample_id for s in samples})
        == len({s.query for s in samples})
        == 300
    )
    assert [s.model_dump() for s in samples] == [s.model_dump() for s in build_eval_dataset()]
    assert Counter(s.category.value for s in samples) == {
        "answerable": 150,
        "unanswerable": 60,
        "multi_doc": 45,
        "conflict": 45,
    }
    assert sum(s.human_gold_pass is not None for s in samples) == 30
    assert sum(s.human_gold_pass is False for s in samples) == 6
    assert {s.expected_doc_ids[0] for s in samples if s.category == EvalCategory.ANSWERABLE} == {
        d.doc_id for d in load_corpus()
    }
    assert all(
        len(set(s.expected_doc_ids)) == 2 for s in samples if s.category == EvalCategory.MULTI_DOC
    )
    assert all(s.query not in {d.title for d in load_corpus()} for s in samples)
    assert Counter(s.category for s in stratified_subset(samples, 20)) == {
        c: 5 for c in EvalCategory
    }
    assert all(s.human_gold_pass is not None for s in stratified_subset(samples, 20))


def test_preview_and_full_export(tmp_path):
    preview = [
        EvalSample.model_validate_json(line)
        for line in (ROOT / "data/samples/eval_preview_20.jsonl").read_text().splitlines()
    ]
    assert len(preview) == 20 and Counter(s.category for s in preview) == {
        c: 5 for c in EvalCategory
    }
    assert [s.model_dump() for s in preview] == [
        s.model_dump() for s in stratified_subset(build_eval_dataset(), 20)
    ]
    target = export_full_eval_dataset(tmp_path)
    assert target.name == "tutor_eval_300.jsonl" and len(target.read_text().splitlines()) == 300


def test_full_300_offline_benchmark_and_reports(service, tmp_path):
    report = run_evaluation(service)
    assert report.sample_count == 300 and report.knowledge_query_count == 240
    assert report.recall_at_5 >= 0.85 and report.citation_accuracy >= 0.90
    assert report.unanswerable_refusal_rate >= 0.80
    assert report.human_alignment_count == 30 and report.judge_human_agreement_rate == 1
    assert report.elapsed_seconds < 5
    assert sum(report.bad_case_counts.values()) == sum(
        r.bad_case_stage is not None for r in report.results
    )
    assert report.representative_bad_cases and all(
        r.remediation for r in report.representative_bad_cases
    )
    assert report.online_results == []
    json_path, md_path = write_reports(report, tmp_path)
    assert json.loads(json_path.read_text())["sample_count"] == 300
    assert (
        "Bad Case attribution" in md_path.read_text()
        and "independent human review pending" in md_path.read_text()
    )


@pytest.mark.parametrize("fenced", [False, True])
def test_llm_judge_actual_router_json_parsing(fenced):
    payload = {
        "faithfulness_score": 4,
        "helpfulness_score": 5,
        "overall_pass": True,
        "rationale": "Grounded and useful.",
    }
    text = json.dumps(payload)
    if fenced:
        text = "```json\n" + text + "\n```"
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "judge",
                "object": "chat.completion",
                "created": 0,
                "model": "deepseek-chat",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
            },
        )

    router = LLMClientRouter(
        AlixSettings(_env_file=None, deepseek_api_key="mock-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    try:
        sample = next(s for s in build_eval_dataset() if s.human_gold_pass is True)
        result = LLMJudge(router).judge(sample, calibration_result(sample))
        assert result.overall_pass and result.judge == "deepseek" and result.fallback_reason is None
        assert seen[0]["model"] == "deepseek-chat"
        assert "human_gold_pass" not in seen[0]["messages"][1]["content"]
    finally:
        router.close()


@pytest.mark.parametrize("failure", ["http", "malformed", "invalid_score", "invalid_bool"])
def test_llm_judge_failure_falls_back_with_provenance(failure):
    router = MagicMock()
    if failure == "http":
        router.chat_completion.side_effect = httpx.ReadTimeout("offline")
    elif failure == "malformed":
        router.chat_completion.return_value = "no JSON"
    else:
        router.chat_completion.return_value = json.dumps(
            {
                "faithfulness_score": 8 if failure == "invalid_score" else 4,
                "helpfulness_score": 4,
                "overall_pass": "true" if failure == "invalid_bool" else True,
                "rationale": "test",
            }
        )
    sample = build_eval_dataset()[0]
    result = LLMJudge(router).judge(sample, calibration_result(sample))
    assert result == OfflineRubricJudge().judge(sample, calibration_result(sample)).model_copy(
        update={"fallback_reason": result.fallback_reason}
    )
    assert result.fallback_reason and result.judge == "offline_rubric"


def fixture_result(**updates):
    base = {
        "sample_id": "fixture",
        "category": EvalCategory.ANSWERABLE,
        "query": "fixture learner query",
        "expected_doc_ids": ["grammar_present_perfect"],
        "recall_at_5": 1,
        "citation_valid": True,
        "refusal_correct": True,
        "answer": "A grounded answer.",
    }
    return SampleEvalResult(**(base | updates))


@pytest.mark.parametrize(
    "updates,expected",
    [
        ({"recall_at_5": 0}, BadCaseStage.RETRIEVAL_MISS),
        ({"refused": True, "refusal_correct": False}, BadCaseStage.REFUSAL_BOUNDARY),
        (
            {
                "source_contains_required_evidence": True,
                "chunk_contains_required_evidence": False,
                "recall_at_5": 0,
            },
            BadCaseStage.CHUNKING_GRANULARITY,
        ),
        ({"citation_valid": False}, BadCaseStage.GENERATION_OR_CITATION),
        ({"conflict_both_sides": False}, BadCaseStage.GENERATION_OR_CITATION),
        ({}, None),
    ],
)
def test_bad_case_stage_diagnosis(updates, expected):
    assert attribute_bad_case(fixture_result(**updates)) == expected


def test_judge_failure_and_human_agreement_denominators():
    failed = JudgeResult(
        faithfulness_score=1, helpfulness_score=1, overall_pass=False, rationale="bad"
    )
    a = fixture_result(judge_result=failed, human_gold_pass=False)
    b = fixture_result(judge_result=failed, human_gold_pass=True)
    assert attribute_bad_case(a) == BadCaseStage.GENERATION_OR_CITATION
    assert human_agreement([a, b, fixture_result()]) == (0.5, 2)
    assert human_agreement([]) == (None, 0)


def test_online_subset_keeps_full_baseline_separate(service):
    # Simulated provider judge verifies online plumbing without claiming live runs.
    class RecordingJudge:
        def __init__(self):
            self.ids = []

        def judge(self, sample, result):
            self.ids.append(sample.sample_id)
            return OfflineRubricJudge().judge(sample, result)

    judge = RecordingJudge()
    report = run_evaluation(service, online_service=service, online_judge=judge, online_limit=20)
    assert len(report.results) == 300 and len(report.online_results) == 20
    assert Counter(r.category for r in report.online_results) == {c: 5 for c in EvalCategory}
    assert report.online_summary["human_alignment_count"] == 20
    assert len(judge.ids) == 40  # Actual output and fixed calibration snapshot, independently.


def test_compose_and_docker_contracts():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    assert {
        "tutor-api",
        "redis",
        "elasticsearch",
        "milvus-standalone",
        "milvus-etcd",
        "milvus-minio",
    } <= set(services)
    assert services["tutor-api"]["environment"]["ALIX_REDIS_URL"] == "redis://redis:6379/0"
    assert "./storage:/app/storage" in services["tutor-api"]["volumes"]
    assert services["tutor-api"]["env_file"] == ".env"
    assert services["redis"]["healthcheck"]
    for name in ("elasticsearch", "milvus-standalone", "milvus-etcd", "milvus-minio"):
        assert services[name]["profiles"] == ["full-search"] and services[name]["healthcheck"]
    dockerfile = (ROOT / "projects/tutor_agent/Dockerfile").read_text()
    assert all(
        word in dockerfile
        for word in (
            "python:3.12-slim",
            "USER tutor",
            "HEALTHCHECK",
            "EXPOSE 8000",
            "uvicorn",
            "--factory",
        )
    )
    for name in (
        "docker-compose.yml",
        "projects/tutor_agent/Dockerfile",
        "projects/tutor_agent/api/app.py",
    ):
        text = (ROOT / name).read_text()
        assert "/" + "Users/" not in text and "/" + "Volumes/" not in text
        assert "sk-" not in text
    ignore = (ROOT / ".dockerignore").read_text()
    assert ".env" in ignore and ".venv" in ignore


def test_cli_offline_subprocess_isolated_from_dotenv(tmp_path):
    # Poison cwd .env; even here offline must neither parse it nor construct a router.
    (tmp_path / ".env").write_text(
        "ALIX_LOG_JSON=not-a-boolean\nALIX_REDIS_URL=redis://invalid:6379\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_tutor_eval.py"),
            "--offline",
            "--output-dir",
            str(tmp_path / "results"),
        ],
        cwd=tmp_path,
        env={**os.environ, "ALIX_REQUIRE_MOUNTED_VOLUME": "false"},
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "300 items" in result.stdout and "Recall@5:" in result.stdout
    assert (tmp_path / "results/datasets/tutor_eval_300.jsonl").is_file()
    assert (tmp_path / "results/artifacts/tutor_eval_report.json").is_file()


@pytest.mark.parametrize(
    "args",
    [
        ["--offline", "--online-limit", "1"],
        ["--online-limit", "-1"],
        ["--online-limit", "301"],
        ["--online-limit", "1"],
    ],
)
def test_cli_rejects_conflicting_or_unconfigured_online_mode(args):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2


def test_stream_and_sync_use_the_same_answer_guard(client):
    sync = client.post("/v1/chat", json={"message": QUERY, "session_id": "sync"}).json()
    frames = events(client.post("/v1/chat/stream", json={"message": QUERY, "session_id": "sse"}))
    assert "".join(p["content"] for name, p in frames if name == "delta") == sync["answer"]
    assert frames[-1][1]["citations"] == sync["citations"]


def test_online_generation_fallback_is_reported(service):
    from projects.tutor_agent.eval.evaluator import evaluate_sample

    router = MagicMock()
    router.is_configured.return_value = True
    router.chat_completion.side_effect = httpx.ReadTimeout("unavailable")
    service.router = service.nodes.router = router
    sample = next(s for s in build_eval_dataset() if s.sample_id == "answerable-001")
    result = evaluate_sample(service, sample)
    assert not result.refused and result.citations
    assert result.generation_source == "local_fallback"
    assert result.generation_error == "ReadTimeout"


def test_stream_trace_survives_until_persistence(client, service, monkeypatch, caplog):
    import logging

    original = service.nodes.persist_state
    seen = []

    def persist(state):
        seen.append(get_request_id())
        return original(state)

    monkeypatch.setattr(service.nodes, "persist_state", persist)
    with caplog.at_level(logging.INFO):
        frames = events(
            client.post(
                "/v1/chat/stream", json={"message": QUERY}, headers={"X-Request-ID": "whole-stream"}
            )
        )
    assert seen == ["whole-stream"] and frames[-1][1]["request_id"] == "whole-stream"
    request_logs = [r for r in caplog.records if getattr(r, "stage", None) == "http.request"]
    assert len(request_logs) == 1 and request_logs[0].elapsed_ms > 0
    assert request_logs[0].extra_data["status"] == 200


async def test_incomplete_stream_does_not_persist_assistant_turn(service):
    from projects.tutor_agent.api.app import stream_turn
    from projects.tutor_agent.api.schemas import ChatRequest

    generator = stream_turn(service, ChatRequest(message=QUERY), "cancelled")
    async for frame in generator:
        if "event: delta" in frame:
            break
    await generator.aclose()
    record = service.store.get_or_create_session("default-session", "default-learner")
    assert record.turns == []


@pytest.mark.parametrize(
    "topic",
    [
        "声纹鉴定",
        "共振峰",
        "formant",
        "SEVIS",
        "F-1",
        "学费",
        "世界排名",
        "公证收费",
        "报名费",
        "蛋糕配方",
        "雷暴概率",
        "线性代数",
        "特征值",
        "比分",
        "票房",
        "堆排序",
        "函数导数",
    ],
)
def test_specific_topics_are_not_domain_blacklist_entries(topic):
    from projects.tutor_agent.graph.nodes import is_out_of_domain

    assert not is_out_of_domain(f"请讲解{topic}的具体内容。")


@pytest.mark.parametrize(
    "query",
    [
        "请核实美国 F-1 visa fee receipt 的真实有效性。",
        "英国的建筑类硕士明年要支付多少 tuition，能提供精确金额吗？",
        "我参加雅思，需要对一段录音给出每毫秒的频率分析数据。",
    ],
)
def test_unsupported_facts_reach_evidence_gate_instead_of_blacklist(service, query):
    from projects.tutor_agent.graph.nodes import is_out_of_domain

    assert not is_out_of_domain(query)
    response = service.chat(query)
    assert response.refused and response.citations == []
    assert response.evidence_reason == "insufficient_evidence"
    assert response.rewrite_count == 1


def test_domain_wrappers_do_not_count_as_content():
    from projects.tutor_agent.graph.nodes import meaningful_tokens

    assert (
        meaningful_tokens("IELTS 雅思 英国 美国 british American 英式 美式 English Speaking")
        == set()
    )
    assert "倒装" in meaningful_tokens("英国雅思倒装")
    assert meaningful_tokens("IELTS 英国 present perfect") == {"present", "perfect"}


def test_rewrite_cannot_manufacture_evidence(service):
    from projects.tutor_agent.graph.nodes import has_content_overlap

    candidate = service.pipeline.retrieve("现在完成时 present perfect").candidates[0]
    candidate = candidate.model_copy(update={"final_score": 0.99})
    state = {
        "user_message": "ZORP-973 fluxmeter calibration parameters?",
        "standalone_query": "ZORP-973 fluxmeter calibration parameters?",
        "active_query": "现在完成时 present perfect have been to",
        "retrieved_candidates": [candidate],
        "tool_results": [],
    }
    assert has_content_overlap(state["active_query"], candidate)
    assert service.nodes.verify_evidence(state) == {
        "evidence_sufficient": False,
        "evidence_reason": "insufficient_evidence",
    }
    assert service.nodes.verified_candidates(state) == []
    # The same source genuinely supports the original grammar question.
    state["user_message"] = state["standalone_query"] = "现在完成时 present perfect"
    assert service.nodes.verify_evidence(state)["evidence_sufficient"] is True
    assert service.nodes.verified_candidates(state)


def test_matching_title_alone_cannot_answer_a_detailed_question(service):
    from projects.tutor_agent.graph.nodes import has_content_overlap, has_evidence_support

    query = "现在完成时 have been to 和 have gone to 怎么区分？"
    candidate = service.pipeline.retrieve(query).candidates[0]
    candidate = candidate.model_copy(
        update={
            "chunk": candidate.chunk.model_copy(
                update={"raw_text": "Learning material unavailable."}
            )
        }
    )
    assert has_content_overlap(query, candidate)
    assert not has_evidence_support(query, candidate)


def test_auxiliaries_do_not_replace_present_perfect_content(service):
    from projects.tutor_agent.graph.nodes import has_content_overlap, meaningful_tokens

    assert meaningful_tokens("have has had been gone") == {"been", "gone"}
    medical = next(
        c
        for c in service.pipeline.retrieve("I have been coughing").candidates
        if c.chunk.doc_id == "scenario_medical"
    )
    assert not has_content_overlap("have been to 和 have gone to 区别", medical)


def test_a2_present_perfect_sse_rewrites_and_widens_retrieval(client, service, monkeypatch):
    original_retrieve = service.pipeline.retrieve
    levels = []

    def record_retrieval(query, *args, **kwargs):
        filters = kwargs.get("filters")
        levels.append(filters.max_cefr_level if filters is not None else None)
        return original_retrieve(query, *args, **kwargs)

    monkeypatch.setattr(service.pipeline, "retrieve", record_retrieval)
    frames = events(
        client.post(
            "/v1/chat/stream",
            json={
                "message": "have been to 和 have gone to 区别",
                "cefr_level": "A2",
                "learner_id": "a2-learner",
                "session_id": "a2-present-perfect",
            },
        )
    )
    retrieval, done = frames[1][1], frames[-1][1]
    assert retrieval["rewrite_count"] == 1
    assert "present perfect" in retrieval["rewritten_query"]
    assert levels[0] == "A2" and "B2" in levels
    assert retrieval["evidence_sufficient"] and not done["refused"]
    cited_docs = {label.split("#", 1)[0] for label in done["citations"]}
    assert "grammar_present_perfect" in cited_docs
    assert not cited_docs & {"scenario_medical", "scenario_bank"}
    answer = "".join(payload["content"] for event, payload in frames if event == "delta")
    assert "FOUNDATION TEMPLATE" in answer
    profile = service.store.get_or_create_profile("a2-learner")
    turn = service.store.get_or_create_session("a2-present-perfect", "a2-learner").turns[-1]
    assert profile.cefr_level.value == "A2"
    assert turn.content == answer and turn.citations == done["citations"]
