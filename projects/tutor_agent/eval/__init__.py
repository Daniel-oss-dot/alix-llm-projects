"""Reproducible corpus evaluation and optional LLM judging."""

from .dataset_builder import build_eval_dataset, export_full_eval_dataset, export_preview
from .evaluator import attribute_bad_case, run_evaluation, write_reports
from .judge import LLMJudge, OfflineRubricJudge, TutorJudge
from .models import BadCaseStage, EvalCategory, EvalSample, EvalSummaryReport, SampleEvalResult

__all__ = [
    "BadCaseStage",
    "EvalCategory",
    "EvalSample",
    "EvalSummaryReport",
    "LLMJudge",
    "OfflineRubricJudge",
    "SampleEvalResult",
    "TutorJudge",
    "attribute_bad_case",
    "build_eval_dataset",
    "export_full_eval_dataset",
    "export_preview",
    "run_evaluation",
    "write_reports",
]
