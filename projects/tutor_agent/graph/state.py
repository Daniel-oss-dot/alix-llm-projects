"""Graph state is per invocation; durable history lives in Redis."""

from typing import TypedDict

from pydantic import BaseModel, Field

from projects.tutor_agent.knowledge import RetrievedCandidate
from projects.tutor_agent.profile import ChatTurn, LearnerProfile, SessionStateRecord
from projects.tutor_agent.tools import ToolExecutionResult


class TutorGraphState(TypedDict, total=False):
    request_id: str
    session_id: str
    learner_id: str
    user_message: str
    standalone_query: str
    active_query: str
    rewrite_count: int
    rewritten_query: str | None
    profile: LearnerProfile
    session: SessionStateRecord
    history_turns: list[ChatTurn]
    tool_results: list[ToolExecutionResult]
    retrieved_candidates: list[RetrievedCandidate]
    recall_empty_or_weak: bool
    evidence_sufficient: bool
    evidence_reason: str
    refused: bool
    answer: str
    generation_source: str
    generation_error: str | None
    citations: list[str]
    stage_timings_ms: dict[str, float]
    retrieval_note: str


class TutorTurnResponse(BaseModel):
    request_id: str
    session_id: str
    learner_id: str
    answer: str
    generation_source: str
    generation_error: str | None
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    standalone_query: str
    rewritten_query: str | None = None
    rewrite_count: int = 0
    evidence_reason: str = ""
    tool_results: list[ToolExecutionResult] = Field(default_factory=list)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_note: str = ""
