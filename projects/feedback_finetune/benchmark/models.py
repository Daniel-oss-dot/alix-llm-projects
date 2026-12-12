"""Per-request timings, aggregate serving runs, and paired comparisons."""

from pydantic import BaseModel


class RequestMetric(BaseModel):
    sample_id: str
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_latency_ms: float
    output_tokens: int
    format_passed: bool | None = None


class ConcurrencyRunSummary(BaseModel):
    backend_label: str
    concurrency: int
    num_requests: int
    wall_time_s: float
    output_tokens_per_sec: float
    requests_per_sec: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    tpot_p50_ms: float | None
    e2e_p50_ms: float
    e2e_p95_ms: float
    format_pass_rate: float | None = None

    @property
    def format_pass_rate_under_load(self) -> float | None:
        return self.format_pass_rate


class ServingBenchmarkReport(BaseModel):
    baseline: ConcurrencyRunSummary
    candidate: ConcurrencyRunSummary
    throughput_speedup: float | None
    p95_latency_reduction_pct: float | None
    format_retention_delta: float | None
    sla_p95_ms: float
    sla_passed: bool
