"""Measure steady-state serving under fixed concurrency with explicit warmup."""

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

from projects.feedback_finetune.data.models import EvalTestRecord
from projects.feedback_finetune.data.rubric import validate_feedback_format

from .models import ConcurrencyRunSummary, RequestMetric, ServingBenchmarkReport

if TYPE_CHECKING:
    from projects.feedback_finetune.training.inference import FeedbackGenerator

_TOKEN_PIECES = re.compile(
    r"[\u3400-\u9fff\U00020000-\U000323af]|[^\s\u3400-\u9fff\U00020000-\U000323af]+"
)


def _request_metric(record, start, first, end, count):
    return RequestMetric(
        sample_id=record.sample_id,
        ttft_ms=(first - start) * 1000 if first is not None else None,
        tpot_ms=(end - first) * 1000 / max(1, count - 1) if first is not None else None,
        e2e_latency_ms=(end - start) * 1000,
        output_tokens=count,
    )


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


async def _measure(
    request: Callable[[EvalTestRecord], Awaitable[tuple[RequestMetric, str]]],
    prompts: Sequence[EvalTestRecord],
    *,
    backend_label: str,
    concurrency: int,
    warmup_requests: int | None,
    validate_format: bool,
    clock: Callable[[], float],
) -> ConcurrencyRunSummary:
    if not prompts or concurrency < 1:
        raise ValueError("Provide prompts and a positive concurrency")
    warmups = min(4, len(prompts)) if warmup_requests is None else warmup_requests
    if warmups < 0:
        raise ValueError("warmup_requests must be nonnegative")
    semaphore = asyncio.Semaphore(concurrency)

    async def run(record):
        async with semaphore:
            return await request(record)

    async def batch(rows):
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run(record)) for record in rows]
        return [task.result() for task in tasks]

    await batch(prompts[i % len(prompts)] for i in range(warmups))
    start = clock()
    results = await batch(prompts)
    wall = clock() - start
    if wall <= 0:
        raise ValueError("Measured wall time must be positive")
    if validate_format:
        for record, (metric, response) in zip(prompts, results, strict=True):
            metric.format_passed = validate_feedback_format(
                response, record.task_type, record.target_cefr
            ).passed
    metrics = [metric for metric, _ in results]
    ttft = [metric.ttft_ms for metric in metrics if metric.ttft_ms is not None]
    tpot = [metric.tpot_ms for metric in metrics if metric.tpot_ms is not None]
    e2e = [metric.e2e_latency_ms for metric in metrics]
    checks = [metric.format_passed for metric in metrics if metric.format_passed is not None]
    return ConcurrencyRunSummary(
        backend_label=backend_label,
        concurrency=concurrency,
        num_requests=len(metrics),
        wall_time_s=wall,
        output_tokens_per_sec=sum(metric.output_tokens for metric in metrics) / wall,
        requests_per_sec=len(metrics) / wall,
        ttft_p50_ms=_percentile(ttft, 0.50),
        ttft_p95_ms=_percentile(ttft, 0.95),
        tpot_p50_ms=_percentile(tpot, 0.50),
        e2e_p50_ms=_percentile(e2e, 0.50),
        e2e_p95_ms=_percentile(e2e, 0.95),
        format_pass_rate=mean(checks) if checks else None,
    )


async def benchmark_openai_streaming_endpoint(
    prompts: Sequence[EvalTestRecord],
    *,
    base_url: str,
    model: str,
    backend_label: str = "vLLM",
    api_key: str = "EMPTY",
    concurrency: int = 1,
    warmup_requests: int | None = None,
    max_tokens: int = 512,
    validate_format: bool = True,
    tokenizer=None,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = 120.0,
    clock: Callable[[], float] = time.perf_counter,
) -> ConcurrencyRunSummary:
    """Count usage tokens when available and measure TTFT from visible content."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {api_key}"},
        transport=transport,
        timeout=timeout,
        trust_env=urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"},
        limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency),
    ) as client:

        async def request(record):
            body = {
                "model": model,
                "messages": [message.model_dump() for message in record.prompt],
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }
            first = None
            count = None
            parts = []
            start = clock()
            async with client.stream("POST", url, json=body) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        end = clock()
                        break
                    if not data:
                        continue
                    chunk = json.loads(data)
                    if chunk.get("error"):
                        raise ValueError("Endpoint returned a streaming error")
                    usage = chunk.get("usage") or {}
                    if usage.get("completion_tokens") is not None:
                        count = usage["completion_tokens"]
                    for choice in chunk.get("choices", []):
                        text = (choice.get("delta") or {}).get("content")
                        if text:
                            if first is None:
                                first = clock()
                            parts.append(text)
                else:
                    raise ValueError(f"Incomplete stream for {record.sample_id}: missing [DONE]")
            result = "".join(parts)
            if count is None:
                count = (
                    len(tokenizer.encode(result, add_special_tokens=False))
                    if tokenizer is not None
                    else len(_TOKEN_PIECES.findall(result))
                )
            return _request_metric(record, start, first, end, count), result

        return await _measure(
            request,
            prompts,
            backend_label=backend_label,
            concurrency=concurrency,
            warmup_requests=warmup_requests,
            validate_format=validate_format,
            clock=clock,
        )


async def benchmark_hf_native(
    prompts: Sequence[EvalTestRecord],
    *,
    generator: "FeedbackGenerator",
    concurrency: int = 1,
    warmup_requests: int | None = None,
    max_tokens: int = 512,
    validate_format: bool = True,
) -> ConcurrencyRunSummary:
    """Serve requests FIFO on a single Transformers worker (one generate call per request)."""
    import torch
    from transformers.generation.streamers import BaseStreamer

    tokenizer = generator.tokenizer
    model = generator.model
    clock = time.perf_counter

    special_ids = set(tokenizer.all_special_ids)

    class TimedStreamer(BaseStreamer):
        def __init__(self):
            self.first = None
            self.prompt_pending = True

        def put(self, value):
            # generate() first submits the prompt, then one generated token per call.
            if self.prompt_pending:
                self.prompt_pending = False
            elif self.first is None and value.item() not in special_ids:
                self.first = clock()

        def end(self):
            pass

    @torch.inference_mode()
    def generate(record, start):
        messages = [message.model_dump() for message in record.prompt]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        streamer = TimedStreamer()
        tokens = model.generate(
            **inputs,
            do_sample=False,
            repetition_penalty=1.0,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.pad_token_id,
            streamer=streamer,
        )[0, inputs["input_ids"].shape[1] :]
        result = tokenizer.decode(tokens, skip_special_tokens=True)
        end = clock()
        return _request_metric(record, start, streamer.first, end, len(tokens)), result

    with ThreadPoolExecutor(max_workers=1) as pool:
        loop = asyncio.get_running_loop()

        async def request(record):
            return await loop.run_in_executor(pool, generate, record, clock())

        return await _measure(
            request,
            prompts,
            backend_label="HF native",
            concurrency=concurrency,
            warmup_requests=warmup_requests,
            validate_format=validate_format,
            clock=clock,
        )


def compare_serving_runs(
    baseline: ConcurrencyRunSummary,
    candidate: ConcurrencyRunSummary,
    sla_p95_ms: float = 3000.0,
) -> ServingBenchmarkReport:
    return ServingBenchmarkReport(
        baseline=baseline,
        candidate=candidate,
        throughput_speedup=(
            candidate.output_tokens_per_sec / baseline.output_tokens_per_sec
            if baseline.output_tokens_per_sec
            else None
        ),
        p95_latency_reduction_pct=(
            100 * (1 - candidate.e2e_p95_ms / baseline.e2e_p95_ms) if baseline.e2e_p95_ms else None
        ),
        format_retention_delta=(
            candidate.format_pass_rate - baseline.format_pass_rate
            if candidate.format_pass_rate is not None and baseline.format_pass_rate is not None
            else None
        ),
        sla_p95_ms=sla_p95_ms,
        sla_passed=candidate.e2e_p95_ms <= sla_p95_ms,
    )


def write_benchmark_reports(
    output_dir: Path,
    runs: list[ConcurrencyRunSummary],
    comparisons: list[ServingBenchmarkReport],
    *,
    configuration: dict | None = None,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_json = output_dir / "vllm_benchmark_report.json"
    report_json.write_text(
        json.dumps(
            {
                "configuration": configuration or {},
                "runs": [run.model_dump() for run in runs],
                "comparisons": [item.model_dump() for item in comparisons],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Feedback serving benchmark",
        "",
        "Warmup requests are excluded. The HF baseline uses one native generation worker.",
        "TTFT and TPOT aggregate responses with visible content. Format rates include empty replies.",
        "",
        (
            "| Backend | Concurrent | Requests | Wall (s) | Output tok/s | Req/s |"
            " TTFT P50/P95 (ms) | TPOT P50 (ms) | E2E P50/P95 (ms) | Format pass |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt(value, spec=".2f"):
        return "—" if value is None else format(value, spec)

    for run in runs:
        lines.append(
            f"| {run.backend_label} | {run.concurrency} | {run.num_requests} | {run.wall_time_s:.2f} |"
            f" {run.output_tokens_per_sec:.2f} | {run.requests_per_sec:.2f} |"
            f" {fmt(run.ttft_p50_ms)} / {fmt(run.ttft_p95_ms)} | {fmt(run.tpot_p50_ms)} |"
            f" {run.e2e_p50_ms:.2f} / {run.e2e_p95_ms:.2f} | {fmt(run.format_pass_rate, '.2%')} |"
        )
    if comparisons:
        lines.extend(
            [
                "",
                (
                    "| Candidate / baseline | Concurrent | Throughput ratio | P95 reduction |"
                    " Format delta (pp) | P95 SLA (ms) | SLA |"
                ),
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for item in comparisons:
            delta = (
                None if item.format_retention_delta is None else 100 * item.format_retention_delta
            )
            lines.append(
                f"| {item.candidate.backend_label} / {item.baseline.backend_label} |"
                f" {item.candidate.concurrency} | {fmt(item.throughput_speedup)} |"
                f" {fmt(item.p95_latency_reduction_pct, '+.2f')}% | {fmt(delta, '+.2f')} |"
                f" {item.sla_p95_ms:g} | {'Pass' if item.sla_passed else 'Fail'} |"
            )
    report_md = output_dir / "vllm_benchmark_report.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_md, report_json
