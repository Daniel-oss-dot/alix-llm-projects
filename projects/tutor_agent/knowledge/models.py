"""Validated knowledge, learner constraints, and retrieval provenance."""

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class CEFRLevel(str, Enum):
    A1 = "A1"
    A2 = "A2"
    B1 = "B1"
    B2 = "B2"
    C1 = "C1"
    C2 = "C2"


def cefr_to_rank(level: CEFRLevel) -> int:
    return list(CEFRLevel).index(CEFRLevel(level)) + 1


class SourceType(str, Enum):
    GRAMMAR_GUIDE = "grammar_guide"
    SCENARIO_DIALOGUE = "scenario_dialogue"
    SPEAKING_EXAM_BANK = "speaking_exam_bank"


class KnowledgeDocument(BaseModel):
    doc_id: str = Field(min_length=1)
    source_type: SourceType
    title: str = Field(min_length=1)
    cefr_level: CEFRLevel
    grammar_tags: list[str] = Field(default_factory=list)
    topic_tags: list[str] = Field(default_factory=list)
    content_markdown: str = Field(min_length=1)
    version_note: str = ""


class KnowledgeChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_type: SourceType
    title: str
    section_path: str
    cefr_level: CEFRLevel
    cefr_rank: int = Field(ge=1, le=6)
    grammar_tags: list[str] = Field(default_factory=list)
    topic_tags: list[str] = Field(default_factory=list)
    raw_text: str
    indexed_text: str
    citation_label: str

    @model_validator(mode="after")
    def consistent_level(self) -> "KnowledgeChunk":
        if self.cefr_rank != cefr_to_rank(self.cefr_level):
            raise ValueError("cefr_rank must agree with cefr_level")
        return self


class RetrievalFilter(BaseModel):
    source_types: list[SourceType] | None = None
    max_cefr_level: CEFRLevel | None = None
    grammar_tags: list[str] | None = None
    boost_grammar_tags: list[str] | None = None

    def matches(self, chunk: KnowledgeChunk) -> bool:
        """None disables a constraint; an explicit empty allow-list matches nothing."""
        return (
            (self.source_types is None or chunk.source_type in self.source_types)
            and (
                self.max_cefr_level is None or chunk.cefr_rank <= cefr_to_rank(self.max_cefr_level)
            )
            and (
                self.grammar_tags is None
                or bool(set(self.grammar_tags).intersection(chunk.grammar_tags))
            )
        )


class RetrievedCandidate(BaseModel):
    chunk: KnowledgeChunk
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0
