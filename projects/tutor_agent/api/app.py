"""FastAPI factory with request tracing and evidence-verified token streaming."""

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import request_context, setup_logging
from alix_common.settings import AlixSettings
from projects.tutor_agent.graph import TutorAgentService
from projects.tutor_agent.graph.nodes import _CITATION_RE, should_rewrite_query
from projects.tutor_agent.graph.state import TutorGraphState, TutorTurnResponse
from projects.tutor_agent.memory import RedisTutorStore, create_redis_client
from projects.tutor_agent.profile import LearnerProfile, LessonReport

from .schemas import ChatRequest, HealthResponse, ProfileUpdateRequest, ReportRequest, StreamEvent

logger = logging.getLogger(__name__)


class TraceMiddleware:
    """Pure ASGI middleware retains context until the final streaming body is sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        incoming = headers.get(b"x-request-id", b"").decode("latin1")
        trace = incoming if re.fullmatch(r"[A-Za-z0-9-]{1,64}", incoming) else uuid4().hex[:12]
        track = "canary" if headers.get(b"x-canary-track") == b"canary" else "stable"
        scope.setdefault("state", {})["request_id"] = trace
        started = time.perf_counter()
        status = 500

        async def traced_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = list(message.get("headers", [])) + [
                    (b"x-request-id", trace.encode()),
                    (b"x-canary-track", track.encode()),
                ]
            await send(message)

        with request_context(trace):
            try:
                await self.app(scope, receive, traced_send)
            finally:
                logger.info(
                    "HTTP request completed",
                    extra={
                        "stage": "http.request",
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                        "extra_data": {"method": scope["method"], "status": status, "track": track},
                    },
                )


def _pieces(text: str, size: int = 48):
    for start in range(0, len(text), size):
        yield text[start : start + size]


async def stream_turn(service: TutorAgentService, body: ChatRequest, trace: str):
    """Never persist partial output on disconnect. Done follows verification and persistence."""
    nodes = service.nodes
    state: TutorGraphState = {
        "request_id": trace,
        "session_id": body.session_id,
        "learner_id": body.learner_id,
        "user_message": body.message,
        "stage_timings_ms": {},
    }

    async def stage(name):
        state.update(await run_in_threadpool(nodes.timed(name), state))

    def frame(event, **data):
        return StreamEvent(event=event, data=data).encode()

    yield frame("meta", request_id=trace, session_id=body.session_id, learner_id=body.learner_id)
    for name in ("load_context", "plan_and_run_tools", "retrieve"):
        await stage(name)
    if should_rewrite_query(state) == "rewrite_query":
        await stage("rewrite_query")
        await stage("retrieve")
    await stage("verify_evidence")
    yield frame(
        "retrieval",
        rewrite_count=state["rewrite_count"],
        rewritten_query=state["rewritten_query"],
        evidence_sufficient=state["evidence_sufficient"],
        evidence_reason=state["evidence_reason"],
        candidate_citations=nodes.allowed_citations(state),
    )
    started = time.perf_counter()
    answer = ""
    if not state["evidence_sufficient"]:
        await stage("refuse_answer")
        for content in _pieces(state["answer"]):
            yield frame("delta", content=content)
    else:
        allowed = set(nodes.allowed_citations(state))
        pending = ""

        # Delay incomplete bracket tokens so hallucinated citations are removed even
        # when the provider splits a label across arbitrarily many token packets.
        def safe_piece(text, final=False):
            nonlocal pending
            pending += text
            boundary = pending.rfind("[")
            hold = boundary >= 0 and "]" not in pending[boundary:] and not final
            cut = boundary if hold else len(pending)
            ready, pending = pending[:cut], pending[cut:]
            return _CITATION_RE.sub(lambda m: m[0] if m[1] in allowed else "", ready)

        online_text = False
        if nodes.online():
            stream = None
            try:
                stream = await service.router.get_async_client(
                    service.provider
                ).chat.completions.create(
                    model=service.router._provider_config(service.provider)[2],
                    messages=nodes.generation_messages(state),
                    stream=True,
                    temperature=0.2,
                )
                async for packet in stream:
                    if packet.choices:
                        content = packet.choices[0].delta.content or ""
                        online_text = online_text or bool(content.strip())
                        safe = safe_piece(content)
                        if safe:
                            answer += safe
                            yield frame("delta", content=safe)
                safe = safe_piece("", final=True)
                if safe:
                    answer += safe
                    yield frame("delta", content=safe)
            except Exception as exc:  # noqa: BLE001 - interrupted provider stream
                logger.warning(
                    "Streaming grounded fallback", extra={"error_code": type(exc).__name__}
                )
                pending = ""
                online_text = False
            finally:
                if stream is not None:
                    try:
                        await stream.close()
                    except Exception as exc:  # noqa: BLE001 - cleanup cannot discard a turn
                        logger.warning(
                            "Stream close failed", extra={"error_code": type(exc).__name__}
                        )
        if not online_text:
            grounded = nodes._offline_answer(state, nodes.verified_candidates(state))
            # Already-delivered text cannot be retracted by SSE. Append a clear local
            # continuation, and persist precisely what the client reconstructed.
            if answer:
                grounded = "\n\n[本地资料补充 / grounded fallback]\n" + grounded
            for content in _pieces(grounded):
                answer += content
                yield frame("delta", content=content)
                await asyncio.sleep(0)
        finalized = nodes.finalize_answer(state, answer)
        suffix = finalized["answer"][len(answer) :]
        if suffix:
            yield frame("delta", content=suffix)
        state.update(finalized)
    state["stage_timings_ms"]["generate_answer"] = (time.perf_counter() - started) * 1000
    await stage("persist_state")
    yield frame(
        "done",
        request_id=trace,
        refused=state["refused"],
        citations=state["citations"],
        tool_calls=[r.model_dump(mode="json") for r in state["tool_results"]],
        stage_timings_ms=state["stage_timings_ms"],
    )


def create_app(
    service: TutorAgentService | None = None,
    settings: AlixSettings | None = None,
) -> FastAPI:
    """Injected services are caller-owned; factory-created resources close on shutdown."""
    settings = settings if settings is not None else AlixSettings(_env_file=None)
    owned = service is None
    if service is None:
        from scripts.run_tutor_demo import build_demo_pipeline

        store = RedisTutorStore(
            create_redis_client(settings.alix_redis_url),
            ttl_seconds=settings.alix_session_ttl_seconds,
        )
        service = TutorAgentService(build_demo_pipeline(), store, router=LLMClientRouter(settings))

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if owned:
                service.store.client.close()
                if service.router is not None:
                    service.router.close()
                    await service.router.aclose()

    app = FastAPI(title="Alix English Speaking Tutor", version="0.3.0", lifespan=lifespan)
    app.state.service = service
    app.add_middleware(TraceMiddleware)

    @app.get("/healthz", response_model=HealthResponse)
    def health():
        try:
            connected = bool(service.store.client.ping())
        except Exception:  # noqa: BLE001 - health must describe a dependency outage
            connected = False
        return HealthResponse(
            environment=settings.alix_env,
            indexed_chunks=len(service.pipeline.vector_store.chunks),
            redis_connected=connected,
            configured_providers={
                p.value: service.router is not None and service.router.is_configured(p)
                for p in LLMProvider
            },
        )

    @app.get("/v1/profiles/{learner_id}", response_model=LearnerProfile)
    def profile(learner_id: str):
        return service.store.get_or_create_profile(learner_id)

    @app.put("/v1/profiles/{learner_id}", response_model=LearnerProfile)
    def update_profile(learner_id: str, body: ProfileUpdateRequest):
        current = service.store.get_or_create_profile(learner_id)
        current = current.model_copy(update=body.model_dump())
        service.store.save_profile(current)
        return current

    def prepare(body: ChatRequest):
        # Validate session ownership before a streaming response sends HTTP headers.
        try:
            service.store.get_or_create_session(body.session_id, body.learner_id)
        except ValueError as exc:
            raise HTTPException(409, "Session belongs to another learner") from exc
        current = service.store.get_or_create_profile(body.learner_id)
        updates = body.model_dump(include={"cefr_level", "weak_grammar_tags"}, exclude_none=True)
        if updates:
            service.store.save_profile(current.model_copy(update=updates))

    @app.post("/v1/chat", response_model=TutorTurnResponse)
    def chat(body: ChatRequest, request: Request):
        prepare(body)
        return service.chat(
            body.message,
            session_id=body.session_id,
            learner_id=body.learner_id,
            request_id=request.state.request_id,
        )

    @app.post("/v1/chat/stream")
    async def chat_stream(body: ChatRequest, request: Request):
        await run_in_threadpool(prepare, body)
        return StreamingResponse(
            stream_turn(service, body, request.state.request_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/sessions/{session_id}/report", response_model=LessonReport)
    def report(session_id: str, body: ReportRequest):
        try:
            return service.generate_report(session_id, body.learner_id)
        except ValueError as exc:
            raise HTTPException(409, "Session belongs to another learner") from exc

    return app


def create_default_app() -> FastAPI:
    settings = AlixSettings()
    setup_logging(settings.alix_log_level, settings.alix_log_json)
    return create_app(settings=settings)
