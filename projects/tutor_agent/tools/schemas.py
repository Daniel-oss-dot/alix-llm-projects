"""Strict shared input contracts for Function Calling, MCP and local execution."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from projects.tutor_agent.knowledge import CEFRLevel


class _ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TopicSearchInput(_ToolInput):
    topic_keyword: str = Field(min_length=1, max_length=120)
    cefr_level: CEFRLevel = CEFRLevel.B1
    category: Literal["exam", "scenario", "any"] = "any"
    top_k: int = Field(default=3, ge=1, le=8, strict=True)


class ExpressionPolishInput(_ToolInput):
    learner_sentence: str = Field(min_length=2, max_length=500)
    target_cefr: CEFRLevel = CEFRLevel.B2
    register_style: Literal["casual_spoken", "ielts_speaking", "business_polite"] = "ielts_speaking"


class WeaknessDrillInput(_ToolInput):
    grammar_tag: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[a-z0-9_ -]+$"
        ),
    ]
    cefr_level: CEFRLevel = CEFRLevel.B1
    count: int = Field(default=3, ge=1, le=5, strict=True)


class ToolExecutionResult(BaseModel):
    tool_name: str
    ok: bool
    degraded: bool = False
    error_code: str | None = None
    data: dict[str, Any]
    citations: list[str] = Field(default_factory=list)
