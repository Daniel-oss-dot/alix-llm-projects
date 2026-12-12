"""Generate held-out predictions and score their five-slot feedback format."""

import itertools
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, TypeVar

from openai import OpenAI
from pydantic import BaseModel

from projects.feedback_finetune.data.models import EvalTestRecord
from projects.feedback_finetune.data.rubric import validate_feedback_format

from .models import FormatEvalReport, GenerationOutputRecord

if TYPE_CHECKING:
    from projects.feedback_finetune.training.inference import FeedbackGenerator

Record = TypeVar("Record", bound=BaseModel)


def read_jsonl(path: Path, record_type: type[Record]) -> list[Record]:
    with path.open(encoding="utf-8") as handle:
        return [record_type.model_validate_json(line) for line in handle if line.strip()]


def write_jsonl(path: Path, records: Iterable[BaseModel]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as handle:
            temporary = Path(handle.name)
            for record in records:
                handle.write(record.model_dump_json() + "\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def match_outputs(
    outputs: list[GenerationOutputRecord], eval_records: list[EvalTestRecord]
) -> dict[str, GenerationOutputRecord]:
    by_id = {out.sample_id: out for out in outputs}
    expected = {record.sample_id for record in eval_records}
    if not expected or len(expected) != len(eval_records) or len(by_id) != len(outputs):
        raise ValueError("Expected nonempty evaluation records and unique sample IDs")
    if by_id.keys() != expected:
        raise ValueError(
            f"Prediction coverage mismatch. Missing: {sorted(expected - by_id.keys())}; "
            f"extra: {sorted(by_id.keys() - expected)}"
        )
    if len({out.model_tag for out in outputs}) != 1:
        raise ValueError("Expected outputs from a single model")
    return by_id


def evaluate_format_compliance(
    outputs: list[GenerationOutputRecord], eval_records: list[EvalTestRecord]
) -> FormatEvalReport:
    by_id = match_outputs(outputs, eval_records)
    by_task = defaultdict(list)
    by_cefr = defaultdict(list)
    violations = Counter()
    checks = []
    for record in eval_records:
        out = by_id[record.sample_id]
        check = validate_feedback_format(out.response, record.task_type, record.target_cefr)
        checks.append(check)
        by_task[record.task_type].append(check.passed)
        by_cefr[record.target_cefr].append(check.passed)
        violations.update(check.violations)
    return FormatEvalReport(
        model_tag=outputs[0].model_tag,
        num_samples=len(checks),
        pass_rate=mean(check.passed for check in checks),
        mean_subcheck_score=mean(check.score for check in checks),
        by_task_pass_rate={task: mean(results) for task, results in by_task.items()},
        by_cefr_pass_rate={level: mean(results) for level, results in by_cefr.items()},
        violation_counts=violations,
    )


def compare_model_formats(reports: dict[str, FormatEvalReport]) -> str:
    tags = ("base", "sft", "dpo")
    lines = [
        "# Held-out feedback format comparison",
        "",
        "| Model | Samples | Format pass rate | Mean subcheck score |",
        "| --- | ---: | ---: | ---: |",
    ]
    for tag in tags:
        report = reports[tag]
        label = "Base" if tag == "base" else tag.upper()
        lines.append(
            f"| {label} | {report.num_samples} | {report.pass_rate:.2%} | "
            f"{report.mean_subcheck_score:.2%} |"
        )
    for left, right in itertools.pairwise(tags):
        delta = (reports[right].pass_rate - reports[left].pass_rate) * 100
        lines.append(f"\n- `{right}_vs_{left}_delta` {delta:+.2f} pp")
    for title, field in (
        ("Pass rate by task", "by_task_pass_rate"),
        ("Pass rate by target CEFR", "by_cefr_pass_rate"),
        ("Violation counts", "violation_counts"),
    ):
        lines.extend(
            ["", f"## {title}", "", "| Check | Base | SFT | DPO |", "| --- | ---: | ---: | ---: |"]
        )
        groups = [getattr(reports[tag], field) for tag in tags]
        counts = field == "violation_counts"
        for name in sorted(set().union(*groups)):
            values = [
                str(group.get(name, 0))
                if counts
                else (f"{group[name]:.2%}" if name in group else "—")
                for group in groups
            ]
            lines.append("| " + " | ".join([getattr(name, "value", name), *values]) + " |")
    return "\n".join(lines) + "\n"


def _prediction(record, model_tag, response, latency_ms, output_tokens):
    return GenerationOutputRecord(
        sample_id=record.sample_id,
        model_tag=model_tag,
        task_type=record.task_type,
        cefr_level=record.target_cefr,
        response=response,
        latency_ms=latency_ms,
        output_tokens=output_tokens,
    )


def generate_predictions_openai_compatible(
    eval_records: list[EvalTestRecord],
    model_tag: str,
    output_dir: Path,
    *,
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
    max_tokens: int = 512,
) -> list[GenerationOutputRecord]:
    outputs = []
    with OpenAI(base_url=base_url, api_key=api_key, timeout=120.0) as client:
        for record in eval_records:
            start = time.perf_counter()
            completion = client.chat.completions.create(
                model=model,
                messages=[message.model_dump() for message in record.prompt],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            elapsed = (time.perf_counter() - start) * 1000
            outputs.append(
                _prediction(
                    record,
                    model_tag,
                    completion.choices[0].message.content or "",
                    elapsed,
                    completion.usage.completion_tokens if completion.usage else 0,
                )
            )
    write_jsonl(output_dir / f"{model_tag}_outputs.jsonl", outputs)
    return outputs


def generate_predictions_local(
    eval_records: list[EvalTestRecord],
    model_tag: str,
    output_dir: Path,
    *,
    generator: "FeedbackGenerator",
    batch_size: int = 4,
    max_tokens: int = 512,
) -> list[GenerationOutputRecord]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    outputs = []
    for offset in range(0, len(eval_records), batch_size):
        batch = eval_records[offset : offset + batch_size]
        start = time.perf_counter()
        responses = generator.generate(
            [record.prompt for record in batch], max_new_tokens=max_tokens
        )
        elapsed = (time.perf_counter() - start) * 1000
        for record, response in zip(batch, responses, strict=True):
            tokens = len(generator.tokenizer.encode(response, add_special_tokens=False))
            outputs.append(_prediction(record, model_tag, response, elapsed, tokens))
    write_jsonl(output_dir / f"{model_tag}_outputs.jsonl", outputs)
    return outputs


def generate_predictions_via_api_or_local(
    eval_records: list[EvalTestRecord],
    model_tag: str,
    output_dir: Path,
    *,
    generator: "FeedbackGenerator | None" = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str = "EMPTY",
    batch_size: int = 4,
    max_tokens: int = 512,
) -> list[GenerationOutputRecord]:
    if generator is not None and base_url is None and model is None:
        return generate_predictions_local(
            eval_records,
            model_tag,
            output_dir,
            generator=generator,
            batch_size=batch_size,
            max_tokens=max_tokens,
        )
    if generator is None and base_url and model:
        return generate_predictions_openai_compatible(
            eval_records,
            model_tag,
            output_dir,
            base_url=base_url,
            model=model,
            api_key=api_key,
            max_tokens=max_tokens,
        )
    raise ValueError("Provide a local generator or an endpoint URL and model")
