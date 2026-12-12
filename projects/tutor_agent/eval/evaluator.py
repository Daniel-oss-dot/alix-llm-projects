"""Run the real tutor stages, score actual evidence, and export actionable failures."""

import json
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from uuid import uuid4

from alix_common.logging import request_context
from projects.tutor_agent.graph import TutorAgentService
from projects.tutor_agent.graph.nodes import should_rewrite_query
from projects.tutor_agent.graph.state import TutorGraphState

from .dataset_builder import build_eval_dataset, stratified_subset
from .judge import OfflineRubricJudge, TutorJudge, calibration_result, human_agreement
from .models import BadCaseStage, EvalCategory, EvalSample, EvalSummaryReport, SampleEvalResult

REMEDIATION = {
    BadCaseStage.CHUNKING_GRANULARITY: "Keep linked rules/examples atomic; add overlapping context and re-index.",
    BadCaseStage.RETRIEVAL_MISS: "Inspect bilingual query terms, CEFR filters and dense/BM25 ranks; rerank a wider pool.",
    BadCaseStage.REFUSAL_BOUNDARY: "Review evidence sufficiency and unsupported factual intent before generation.",
    BadCaseStage.GENERATION_OR_CITATION: "Constrain generation to verified labels and explain both contextual rules.",
}


def attribute_bad_case(result: SampleEvalResult) -> BadCaseStage | None:
    if result.source_contains_required_evidence and not result.chunk_contains_required_evidence:
        return BadCaseStage.CHUNKING_GRANULARITY
    if result.recall_at_5 is not None and result.recall_at_5 < 1:
        return BadCaseStage.RETRIEVAL_MISS
    if not result.refusal_correct:
        return BadCaseStage.REFUSAL_BOUNDARY
    if (
        (result.category != EvalCategory.UNANSWERABLE and not result.citation_valid)
        or result.conflict_both_sides is False
        or (result.judge_result is not None and not result.judge_result.overall_pass)
    ):
        return BadCaseStage.GENERATION_OR_CITATION
    return None


def _context_covered(answer: str, contexts: list[str]) -> bool:
    aliases = {
        "speaking": ("speaking", "口语"),
        "writing": ("writing", "写作"),
        "british": ("british", "英式"),
        "american": ("american", "美式"),
        "which": ("which",),
        "that": ("that",),
        "were": ("were",),
        "was": ("was",),
    }
    return all(any(term in answer.lower() for term in aliases.get(c, (c,))) for c in contexts)


def evaluate_sample(
    service: TutorAgentService, sample: EvalSample, judge: TutorJudge | None = None
) -> SampleEvalResult:
    """Same timed nodes and routing as the compiled graph, retaining retrieval diagnostics."""
    started = time.perf_counter()
    run_id = uuid4().hex[:12]
    service.store.get_or_create_profile(run_id, sample.cefr_level)
    state: TutorGraphState = {
        "request_id": run_id,
        "session_id": run_id,
        "learner_id": run_id,
        "user_message": sample.query,
        "stage_timings_ms": {},
    }
    nodes = service.nodes

    def stage(name):
        state.update(nodes.timed(name)(state))

    with request_context(run_id):
        for name in ("load_context", "plan_and_run_tools", "retrieve"):
            stage(name)
        if should_rewrite_query(state) == "rewrite_query":
            stage("rewrite_query")
            stage("retrieve")
        stage("verify_evidence")
        stage("generate_answer" if state["evidence_sufficient"] else "refuse_answer")
        stage("persist_state")
    candidates = state["retrieved_candidates"][:5]
    docs = list(dict.fromkeys(c.chunk.doc_id for c in candidates))
    expected = set(sample.expected_doc_ids)
    citations = state["citations"]
    allowed = set(nodes.allowed_citations(state))
    citation_docs = {label.split("#", 1)[0] for label in citations}
    citation_valid = (
        bool(citations) and set(citations) <= allowed and bool(citation_docs & expected)
    )
    both = None
    if sample.category == EvalCategory.CONFLICT:
        both = expected <= citation_docs and _context_covered(
            state["answer"], sample.required_contexts
        )
    result = SampleEvalResult(
        sample_id=sample.sample_id,
        category=sample.category,
        query=sample.query,
        expected_doc_ids=sample.expected_doc_ids,
        retrieved_doc_ids=docs,
        retrieved_citations=sorted(allowed),
        retrieved_evidence={
            c.chunk.citation_label: c.chunk.raw_text for c in nodes.verified_candidates(state)
        },
        citations=citations,
        answer=state["answer"],
        refused=state["refused"],
        generation_source=state.get("generation_source", "local"),
        generation_error=state.get("generation_error"),
        recall_at_5=len(set(docs) & expected) / len(expected) if expected else None,
        citation_valid=citation_valid,
        refusal_correct=(
            state["refused"] and not citations if not expected else not state["refused"]
        ),
        conflict_both_sides=both,
        latency_ms=(time.perf_counter() - started) * 1000,
        human_gold_pass=sample.human_gold_pass,
    )
    scorer = judge or OfflineRubricJudge()
    result.judge_result = scorer.judge(sample, result)
    if sample.human_gold_pass is not None and sample.gold_response is not None:
        result.calibration_judgment = scorer.judge(sample, calibration_result(sample))
    result.bad_case_stage = attribute_bad_case(result)
    if result.bad_case_stage:
        result.remediation = REMEDIATION[result.bad_case_stage]
    # Evaluation sessions are isolated; reclaim temporary memory between rows.
    service.store.delete_session(run_id)
    service.store.client.delete(f"alix:profile:{run_id}")
    return result


def _metrics(rows: list[SampleEvalResult]) -> dict:
    knowledge = [r for r in rows if r.recall_at_5 is not None]
    answered = [r for r in knowledge if not r.refused]
    unsupported = [r for r in rows if r.category == EvalCategory.UNANSWERABLE]
    conflicts = [r for r in rows if r.category == EvalCategory.CONFLICT]
    return {
        "count": len(rows),
        "recall_at_5": mean(r.recall_at_5 for r in knowledge) if knowledge else None,
        "citation_accuracy": mean(r.citation_valid for r in answered) if answered else None,
        "citation_denominator": len(answered),
        "refusal_rate": mean(r.refused for r in rows) if rows else None,
        "unanswerable_refusal_rate": mean(r.refusal_correct for r in unsupported)
        if unsupported
        else None,
        "conflict_both_sides_rate": mean(r.conflict_both_sides for r in conflicts)
        if conflicts
        else None,
        "mean_latency_ms": mean(r.latency_ms for r in rows) if rows else None,
    }


def run_evaluation(
    service: TutorAgentService,
    samples: list[EvalSample] | None = None,
    *,
    online_service: TutorAgentService | None = None,
    online_judge: TutorJudge | None = None,
    online_limit: int = 0,
) -> EvalSummaryReport:
    if online_limit < 0:
        raise ValueError("online_limit cannot be negative")
    if online_limit and (online_service is None or online_judge is None):
        raise ValueError("Online subset requires generation service AND judge")
    started = time.perf_counter()
    samples = samples if samples is not None else build_eval_dataset()
    rows = [evaluate_sample(service, s) for s in samples]
    metrics = _metrics(rows)
    online = [
        evaluate_sample(online_service, s, online_judge)
        for s in stratified_subset(samples, online_limit)
    ]
    agreement, count = human_agreement(rows)
    online_agreement, online_count = human_agreement(online)
    return EvalSummaryReport(
        sample_count=len(rows),
        knowledge_query_count=sum(r.recall_at_5 is not None for r in rows),
        recall_at_5=metrics["recall_at_5"] or 0,
        citation_accuracy=metrics["citation_accuracy"] or 0,
        citation_denominator=metrics["citation_denominator"],
        unanswerable_refusal_rate=metrics["unanswerable_refusal_rate"] or 0,
        conflict_both_sides_rate=metrics["conflict_both_sides_rate"] or 0,
        judge_human_agreement_rate=agreement,
        human_alignment_count=count,
        elapsed_seconds=time.perf_counter() - started,
        categories={c.value: _metrics([r for r in rows if r.category == c]) for c in EvalCategory},
        bad_case_counts={s.value: sum(r.bad_case_stage == s for r in rows) for s in BadCaseStage},
        representative_bad_cases=[r for r in rows if r.bad_case_stage][:10],
        results=rows,
        online_results=online,
        online_summary={
            **_metrics(online),
            "judge_human_agreement_rate": online_agreement,
            "human_alignment_count": online_count,
            "judge_sources": dict(Counter(r.judge_result.judge for r in online)),
            "generation_sources": dict(Counter(r.generation_source for r in online)),
            "generation_fallback_count": sum(
                r.generation_source == "local_fallback" for r in online
            ),
            "judge_fallback_count": sum(r.judge_result.fallback_reason is not None for r in online),
            "mean_faithfulness_score": mean(r.judge_result.faithfulness_score for r in online)
            if online
            else None,
            "mean_helpfulness_score": mean(r.judge_result.helpfulness_score for r in online)
            if online
            else None,
        },
    )


def write_reports(report: EvalSummaryReport, artifacts_dir: str | Path) -> tuple[Path, Path]:
    target = Path(artifacts_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path, md_path = target / "tutor_eval_report.json", target / "tutor_eval_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    lines = [
        "# Tutor evaluation / 口语导师评测",
        "",
        (
            f"Dataset: {report.dataset_version}; {report.sample_count} queries; "
            f"{report.elapsed_seconds:.3f}s. Local development benchmark, not a held-out study."
        ),
        "",
        f"- Recall@5 ({report.knowledge_query_count} knowledge queries): {report.recall_at_5:.4f}",
        f"- Citation accuracy ({report.citation_denominator} non-refused knowledge answers): {report.citation_accuracy:.4f}",
        f"- Unsupported refusal rate: {report.unanswerable_refusal_rate:.4f}",
        f"- Conflict both-sides rate: {report.conflict_both_sides_rate:.4f}",
        f"- Seed judge/gold agreement: {report.judge_human_agreement_rate} (n={report.human_alignment_count})",
        f"- Calibration provenance: {report.calibration_provenance}",
        "",
        "| Category | Count | Recall@5 | Citation accuracy | Refusal rate | Mean ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in report.categories.items():
        lines.append(
            f"| {name} | {row['count']} | {row['recall_at_5']} | {row['citation_accuracy']} | "
            f"{row['refusal_rate']} | {row['mean_latency_ms']:.2f} |"
        )
    lines += ["", "## Bad Case attribution", "", json.dumps(report.bad_case_counts), ""]
    for r in report.representative_bad_cases:
        lines += [
            f"### {r.sample_id}: {r.bad_case_stage.value}",
            "",
            r.query,
            "",
            f"Expected: {r.expected_doc_ids}; retrieved: {r.retrieved_doc_ids}",
            f"Recall: {r.recall_at_5}; refused: {r.refused}; citation valid: {r.citation_valid}",
            f"Remediation: {r.remediation}",
            "",
        ]
    lines += [
        "## Online subset (separate from full-300 baseline)",
        "",
        "```json",
        json.dumps(report.online_summary, indent=2),
        "```",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
