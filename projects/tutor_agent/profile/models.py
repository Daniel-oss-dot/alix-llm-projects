"""Portable, JSON-serializable learner and conversation records."""

from typing import Literal

from pydantic import BaseModel, Field

from projects.tutor_agent.knowledge import CEFRLevel


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    citations: list[str] = Field(default_factory=list)
    rewritten_query: str | None = None
    refused: bool = False
    tool_calls: list[str] = Field(default_factory=list)


class LearnerProfile(BaseModel):
    learner_id: str = Field(min_length=1)
    cefr_level: CEFRLevel = CEFRLevel.B1
    weak_grammar_tags: list[str] = Field(default_factory=list)
    target_exam: str = "IELTS Speaking"
    practiced_topics: list[str] = Field(default_factory=list)
    recent_mistakes: list[str] = Field(default_factory=list)


class SessionStateRecord(BaseModel):
    session_id: str = Field(min_length=1)
    learner_id: str = Field(min_length=1)
    turns: list[ChatTurn] = Field(default_factory=list)
    citations_history: list[str] = Field(default_factory=list)
    active_topic: str = ""


class LessonReport(BaseModel):
    session_id: str
    learner_id: str
    cefr_level: CEFRLevel
    turn_count: int = Field(ge=0)
    covered_citations: list[str]
    focus_weak_tags: list[str]
    summary_markdown: str = Field(min_length=1)
    practice_checklist: list[str] = Field(min_length=3)
