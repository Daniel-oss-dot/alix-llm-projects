"""Validated HTTP inputs and documented SSE payloads."""

from pydantic import BaseModel, Field, field_validator

from projects.tutor_agent.knowledge import CEFRLevel


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    learner_id: str = Field(default="default-learner", min_length=1, max_length=128)
    cefr_level: CEFRLevel | None = None
    weak_grammar_tags: list[str] | None = None

    @field_validator("message", "session_id", "learner_id")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must contain non-whitespace characters")
        return value.strip()


class ProfileUpdateRequest(BaseModel):
    cefr_level: CEFRLevel
    weak_grammar_tags: list[str] = Field(default_factory=list)
    target_exam: str = "IELTS Speaking"


class ReportRequest(BaseModel):
    learner_id: str = Field(min_length=1, max_length=128)


class HealthResponse(BaseModel):
    status: str = "ok"
    environment: str
    indexed_chunks: int
    redis_connected: bool
    configured_providers: dict[str, bool]
    canary_ready: bool = True


class StreamEvent(BaseModel):
    """Wire envelope: the payload is serialized on a single SSE data line."""

    event: str
    data: dict

    def encode(self) -> str:
        import json

        return f"event: {self.event}\ndata: {json.dumps(self.data, ensure_ascii=False)}\n\n"
