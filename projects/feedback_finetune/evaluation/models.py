"""Records exchanged by the feedback evaluation tools."""

from typing import Literal

from pydantic import BaseModel, Field

from projects.feedback_finetune.data.models import CEFRLevel, FeedbackTaskType

BlindWinner = Literal["A", "B", "tie"]


class GenerationOutputRecord(BaseModel):
    sample_id: str
    model_tag: str
    task_type: FeedbackTaskType
    cefr_level: CEFRLevel
    response: str
    latency_ms: float = Field(default=0.0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class FormatEvalReport(BaseModel):
    model_tag: str
    num_samples: int
    pass_rate: float
    mean_subcheck_score: float
    by_task_pass_rate: dict[FeedbackTaskType, float]
    by_cefr_pass_rate: dict[CEFRLevel, float]
    violation_counts: dict[str, int]


class BlindPairPublic(BaseModel):
    blind_id: str
    sample_id: str
    task_type: FeedbackTaskType
    cefr_level: CEFRLevel
    user_prompt: str
    option_a: str
    option_b: str


class BlindVoteRecord(BaseModel):
    blind_id: str
    winner: BlindWinner
    task_type: FeedbackTaskType | None = None
    reason: str = ""
    position_consistent: bool | None = None
    first_order_winner: BlindWinner | None = None
    swapped_order_winner: BlindWinner | None = None


class TaskPreferenceSummary(BaseModel):
    dpo_wins: int
    sft_wins: int
    ties: int
    dpo_win_rate_excl_ties: float
    dpo_preference_score: float


class PreferenceEvalReport(TaskPreferenceSummary):
    total_votes: int
    wilson_ci_95: tuple[float, float]
    position_a_win_rate: float
    position_a_wins: int
    position_b_wins: int
    position_checks: int
    position_inconsistent: int
    same_position_disagreements: int
    by_task: dict[FeedbackTaskType, TaskPreferenceSummary]
