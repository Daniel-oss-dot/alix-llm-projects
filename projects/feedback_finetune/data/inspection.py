"""Verify split ownership, measure leakage and report dataset composition."""

import re
from collections import Counter
from collections.abc import Sequence
from math import ceil

from pydantic import BaseModel

from .deduplication import NearDuplicateIndex, max_cross_similarity, normalized_hash
from .models import DPORecord, EvalTestRecord, FeedbackDataset, FunnelReport, SFTRecord
from .rubric import CJK

_TOKEN_PARTS = re.compile(r"[A-Za-z0-9]+|[^\s\w]", re.UNICODE)


def estimate_tokens(text: str) -> int:
    """Budget proxy using English word lengths, punctuation and individual CJK characters."""
    return len(CJK.findall(text)) + sum(ceil(len(part) / 4) for part in _TOKEN_PARTS.findall(text))


class LeakageReport(BaseModel):
    passed: bool
    eval_exact_overlap: int
    max_eval_jaccard: float
    train_val_exact_overlap: int
    train_val_near_overlap: int
    dpo_wrong_split: int


def audit_dataset_leakage(
    sft_train: Sequence[SFTRecord],
    sft_val: Sequence[SFTRecord],
    eval_test: Sequence[EvalTestRecord],
    dpo_train: Sequence[DPORecord] = (),
    dpo_val: Sequence[DPORecord] = (),
) -> LeakageReport:
    train_prompts = {r.messages[1].content for r in sft_train}
    val_prompts = {r.messages[1].content for r in sft_val}
    dpo_train_prompts = {r.prompt[1].content for r in dpo_train}
    dpo_val_prompts = {r.prompt[1].content for r in dpo_val}
    train_texts, val_texts = [r.learner_text for r in sft_train], [r.learner_text for r in sft_val]
    training_views = (
        (train_prompts | dpo_train_prompts, val_prompts | dpo_val_prompts),
        (
            set(train_texts) | {r.learner_text for r in dpo_train},
            set(val_texts) | {r.learner_text for r in dpo_val},
        ),
    )
    eval_views = ([r.prompt[1].content for r in eval_test], [r.learner_text for r in eval_test])
    eval_exact, train_val_exact, train_val_near, max_eval = 0, 0, 0, 0.0
    for (train, val), held_out in zip(training_views, eval_views, strict=True):
        train_hashes = {normalized_hash(text) for text in train}
        val_hashes = {normalized_hash(text) for text in val}
        train_val_exact = max(train_val_exact, len(train_hashes & val_hashes))
        training_hashes = train_hashes | val_hashes
        eval_exact = max(
            eval_exact, sum(normalized_hash(text) in training_hashes for text in held_out)
        )
        max_eval = max(max_eval, max_cross_similarity(list(train | val), held_out))
        near = NearDuplicateIndex()
        for text in train:
            near.add(text)
        train_val_near = max(train_val_near, sum(near.is_near_duplicate(text) for text in val))
    wrong_split = 0
    # Compare evidence and identity too: the DPO prompt must be the exact SFT parent.
    for sft, dpo in ((sft_train, dpo_train), (sft_val, dpo_val)):
        parents = {r.sample_id: r for r in sft}
        wrong_split += sum(
            r.sample_id not in parents
            or r.prompt != parents[r.sample_id].messages[:-1]
            or r.learner_text != parents[r.sample_id].learner_text
            or r.chosen != parents[r.sample_id].messages[-1:]
            for r in dpo
        )
    return LeakageReport(
        passed=(
            not any((eval_exact, train_val_exact, train_val_near, wrong_split)) and max_eval < 0.65
        ),
        eval_exact_overlap=eval_exact,
        max_eval_jaccard=max_eval,
        train_val_exact_overlap=train_val_exact,
        train_val_near_overlap=train_val_near,
        dpo_wrong_split=wrong_split,
    )


def _percentiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return (
        {f"p{p}": ordered[ceil(p / 100 * len(ordered)) - 1] for p in (50, 90, 95, 99, 100)}
        if ordered
        else {}
    )


def describe_dataset(dataset: FeedbackDataset) -> None:
    report = dataset.report
    for name in ("sft_train", "sft_val", "dpo_train", "dpo_val", "eval_test"):
        records = getattr(dataset, name)
        setattr(report, f"final_{name}", len(records))
        dimensions = {
            "task": Counter(r.task_type.value for r in records),
            "cefr": Counter(r.cefr_level.value for r in records),
            "task_cefr": Counter(f"{r.task_type.value} / {r.cefr_level.value}" for r in records),
            "source_dataset": Counter(r.source_dataset for r in records),
            "source_mode": Counter(r.source_mode for r in records),
        }
        if name.startswith("dpo"):
            dimensions["rejection_type"] = Counter(r.rejection_type for r in records)
        report.distributions[name] = {
            key: dict(sorted(counts.items())) for key, counts in dimensions.items()
        }
        lengths = {"prompt": [], "response": []}
        if name.startswith("dpo"):
            lengths["rejected"] = []
        for record in records:
            if isinstance(record, SFTRecord):
                prompt, response = record.messages[:-1], record.messages[-1].content
            elif isinstance(record, DPORecord):
                prompt, response = record.prompt, record.chosen[0].content
                lengths["rejected"].append(estimate_tokens(record.rejected[0].content))
            else:
                prompt, response = record.prompt, record.reference_feedback
            lengths["prompt"].append(sum(estimate_tokens(msg.content) for msg in prompt))
            lengths["response"].append(estimate_tokens(response))
        report.token_length_percentiles[name] = {
            key: _percentiles(values) for key, values in lengths.items()
        }


def format_report(report: FunnelReport) -> str:
    counts = report.model_dump(exclude={"distributions", "token_length_percentiles", "leakage"})
    lines = ["# Phase 4 feedback data funnel", "", "| Stage | Count |", "| --- | ---: |"]
    lines.extend(f"| {name} | {value:,} |" for name, value in counts.items())
    lines.extend(["", "## Leakage audit", "", "| Check | Result |", "| --- | --- |"])
    lines.extend(f"| {key} | {value} |" for key, value in report.leakage.items())
    for split, dimensions in report.distributions.items():
        lines.extend(
            ["", f"## {split}", "", "| Dimension | Value | Count |", "| --- | --- | ---: |"]
        )
        for dimension, values in dimensions.items():
            lines.extend(
                f"| {dimension} | {value} | {count:,} |" for value, count in values.items()
            )
        lines.extend(
            [
                "",
                "Estimated token lengths",
                "",
                "| Text | P50 | P90 | P95 | P99 | Max |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for name, stats in report.token_length_percentiles[split].items():
            values = " | ".join(str(stats.get(f"p{p}", "–")) for p in (50, 90, 95, 99, 100))
            lines.append(f"| {name} | {values} |")
    return "\n".join(lines) + "\n"
