"""Validated records and provenance for dataset exports."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from projects.tutor_agent.knowledge.models import CEFRLevel


class FeedbackTaskType(str, Enum):
    ESSAY_FEEDBACK = "essay_feedback"
    SPOKEN_CORRECTION = "spoken_correction"
    GRAMMAR_EXPLANATION = "grammar_explanation"


SourceMode = Literal["offline_seed", "hf_structured", "hf+llm_distilled", "fallback_seed"]


class RawLearnerRecord(BaseModel):
    task_type: FeedbackTaskType
    cefr_level: CEFRLevel
    learner_text: str
    source_dataset: str
    source_id: str
    source_mode: SourceMode
    target_text: str = ""
    prompt: str = ""
    evaluation: str = ""
    band: float | None = None
    grammar_category: str = ""


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class FeedbackRecord(BaseModel):
    sample_id: str
    task_type: FeedbackTaskType
    cefr_level: CEFRLevel
    source_dataset: str
    source_id: str
    source_mode: SourceMode
    learner_text: str


class SFTRecord(FeedbackRecord):
    messages: list[Message]


class DPORecord(FeedbackRecord):
    prompt: list[Message]
    chosen: list[Message]
    rejected: list[Message]
    rejection_type: Literal["blunt_preachy_tone", "cefr_level_mismatch", "format_slot_drift"]


class EvalTestRecord(FeedbackRecord):
    prompt: list[Message]
    reference_feedback: str
    target_cefr: CEFRLevel


class FunnelReport(BaseModel):
    raw_total: int = 0
    dropped_exact_dup: int = 0
    dropped_length: int = 0
    dropped_quality_format: int = 0
    dropped_near_dup: int = 0
    dropped_eval_proximity: int = 0
    unused_clean: int = 0
    final_sft_train: int = 0
    final_sft_val: int = 0
    final_dpo_train: int = 0
    final_dpo_val: int = 0
    final_eval_test: int = 0
    distill_attempted: int = 0
    distill_accepted: int = 0
    distributions: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    token_length_percentiles: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    leakage: dict = Field(default_factory=dict)


class FeedbackDataset(BaseModel):
    sft_train: list[SFTRecord]
    sft_val: list[SFTRecord]
    dpo_train: list[DPORecord]
    dpo_val: list[DPORecord]
    eval_test: list[EvalTestRecord]
    report: FunnelReport
