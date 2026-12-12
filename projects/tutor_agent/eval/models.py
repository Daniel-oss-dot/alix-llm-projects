"""Serializable evaluation contracts with explicit denominators and judge provenance."""

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from projects.tutor_agent.knowledge import CEFRLevel


class EvalCategory(str, Enum):
    ANSWERABLE = "answerable"
    UNANSWERABLE = "unanswerable"
    MULTI_DOC = "multi_doc"
    CONFLICT = "conflict"


class BadCaseStage(str, Enum):
    CHUNKING_GRANULARITY = "chunking_granularity"
    RETRIEVAL_MISS = "retrieval_miss"
    REFUSAL_BOUNDARY = "refusal_boundary"
    GENERATION_OR_CITATION = "generation_or_citation"


class GoldResponse(BaseModel):
    answer: str
    refused: bool = False
    citations: list[str] = Field(default_factory=list)
    retrieved_evidence: dict[str, str] = Field(default_factory=dict)


class EvalSample(BaseModel):
    sample_id: str
    category: EvalCategory
    query: str = Field(min_length=8)
    expected_doc_ids: list[str] = Field(default_factory=list)
    cefr_level: CEFRLevel = CEFRLevel.C2
    required_contexts: list[str] = Field(default_factory=list)
    human_gold_pass: bool | None = None
    gold_response: GoldResponse | None = None
    annotation_source: str | None = None

    @model_validator(mode="after")
    def relevance_contract(self):
        count = len(set(self.expected_doc_ids))
        if self.category == EvalCategory.UNANSWERABLE and count:
            raise ValueError("Unanswerable items cannot have supporting documents")
        if self.category != EvalCategory.UNANSWERABLE and not count:
            raise ValueError("Knowledge-backed items need expected documents")
        if self.category == EvalCategory.MULTI_DOC and count != 2:
            raise ValueError("Multi-document items require exactly two distinct documents")
        return self


class JudgeResult(BaseModel):
    faithfulness_score: int = Field(ge=1, le=5, strict=True)
    helpfulness_score: int = Field(ge=1, le=5, strict=True)
    overall_pass: bool = Field(strict=True)
    rationale: str
    judge: str = "offline_rubric"
    fallback_reason: str | None = None


class SampleEvalResult(BaseModel):
    sample_id: str
    category: EvalCategory
    query: str
    expected_doc_ids: list[str]
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    retrieved_citations: list[str] = Field(default_factory=list)
    retrieved_evidence: dict[str, str] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    answer: str = ""
    generation_source: str = "local"
    generation_error: str | None = None
    refused: bool = False
    recall_at_5: float | None = None
    citation_valid: bool = False
    refusal_correct: bool = True
    conflict_both_sides: bool | None = None
    judge_result: JudgeResult | None = None
    latency_ms: float = 0
    bad_case_stage: BadCaseStage | None = None
    remediation: str | None = None
    # Explicit evidence for diagnosing chunking; never inferred from low recall alone.
    source_contains_required_evidence: bool = False
    chunk_contains_required_evidence: bool = True
    human_gold_pass: bool | None = None
    calibration_judgment: JudgeResult | None = None


class EvalSummaryReport(BaseModel):
    dataset_version: str = "phase3-v1"
    sample_count: int
    knowledge_query_count: int
    recall_at_5: float
    citation_accuracy: float
    citation_denominator: int
    unanswerable_refusal_rate: float
    conflict_both_sides_rate: float
    judge_human_agreement_rate: float | None
    human_alignment_count: int
    calibration_provenance: str = "Author-curated seed labels; independent human review pending"
    elapsed_seconds: float
    categories: dict[str, dict]
    bad_case_counts: dict[str, int]
    representative_bad_cases: list[SampleEvalResult]
    results: list[SampleEvalResult]
    online_results: list[SampleEvalResult] = Field(default_factory=list)
    online_summary: dict = Field(default_factory=dict)
