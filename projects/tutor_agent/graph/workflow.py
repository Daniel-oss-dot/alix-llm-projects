"""Compiled LangGraph topology and the public tutor service facade."""

from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import request_context
from projects.tutor_agent.memory import RedisTutorStore
from projects.tutor_agent.profile import LessonReport, generate_lesson_report
from projects.tutor_agent.retrieval import HybridRetrievalPipeline
from projects.tutor_agent.tools import ToolExecutor, TutorToolset

from .nodes import TutorGraphNodes, route_after_verification, should_rewrite_query
from .state import TutorGraphState, TutorTurnResponse


def build_tutor_graph(
    pipeline: HybridRetrievalPipeline,
    store: RedisTutorStore,
    tool_executor: ToolExecutor | None = None,
    router: LLMClientRouter | None = None,
    provider: LLMProvider = LLMProvider.DASHSCOPE,
    *,
    enable_llm_tool_calling: bool = True,
    min_recall_score: float = 0.28,
    min_evidence_score: float = 0.18,
    _nodes: TutorGraphNodes | None = None,
) -> CompiledStateGraph:
    executor = tool_executor or ToolExecutor(TutorToolset(pipeline, router, provider))
    nodes = _nodes or TutorGraphNodes(
        pipeline,
        store,
        executor,
        router,
        provider,
        enable_llm_tool_calling=enable_llm_tool_calling,
        min_recall_score=min_recall_score,
        min_evidence_score=min_evidence_score,
    )
    graph = StateGraph(TutorGraphState)
    for name in (
        "load_context",
        "plan_and_run_tools",
        "retrieve",
        "rewrite_query",
        "verify_evidence",
        "refuse_answer",
        "generate_answer",
        "persist_state",
    ):
        graph.add_node(name, nodes.timed(name))
    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "plan_and_run_tools")
    graph.add_edge("plan_and_run_tools", "retrieve")
    graph.add_conditional_edges(
        "retrieve", should_rewrite_query, ["rewrite_query", "verify_evidence"]
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_conditional_edges(
        "verify_evidence", route_after_verification, ["generate_answer", "refuse_answer"]
    )
    graph.add_edge("generate_answer", "persist_state")
    graph.add_edge("refuse_answer", "persist_state")
    graph.add_edge("persist_state", END)
    return graph.compile()


class TutorAgentService:
    def __init__(
        self,
        pipeline: HybridRetrievalPipeline,
        store: RedisTutorStore | None = None,
        tool_executor: ToolExecutor | None = None,
        router: LLMClientRouter | None = None,
        provider: LLMProvider = LLMProvider.DASHSCOPE,
        **graph_options,
    ):
        self.store = store if store is not None else RedisTutorStore()
        self.router, self.provider = router, provider
        self.tool_executor = tool_executor or ToolExecutor(TutorToolset(pipeline, router, provider))
        self.pipeline = pipeline
        self.nodes = TutorGraphNodes(
            pipeline, self.store, self.tool_executor, router, provider, **graph_options
        )
        self.graph = build_tutor_graph(
            pipeline,
            self.store,
            self.tool_executor,
            router,
            provider,
            _nodes=self.nodes,
            **graph_options,
        )

    def chat(
        self,
        user_message: str,
        *,
        session_id: str = "demo",
        learner_id: str = "demo-learner",
        request_id: str | None = None,
    ) -> TutorTurnResponse:
        if not user_message.strip() or not session_id.strip() or not learner_id.strip():
            raise ValueError("Message, session_id and learner_id must be nonempty")
        with request_context(request_id or uuid4().hex[:12]) as trace_id:
            state = self.graph.invoke(
                {
                    "request_id": trace_id,
                    "session_id": session_id,
                    "learner_id": learner_id,
                    "user_message": user_message.strip(),
                    "stage_timings_ms": {},
                }
            )
        return TutorTurnResponse.model_validate(
            {key: state[key] for key in TutorTurnResponse.model_fields if key in state}
        )

    def generate_report(self, session_id: str, learner_id: str) -> LessonReport:
        session = self.store.get_or_create_session(session_id, learner_id)
        profile = self.store.get_or_create_profile(learner_id)
        return generate_lesson_report(session, profile, self.router, self.provider)
