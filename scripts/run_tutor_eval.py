"""Evaluate 300 local tutor turns, optionally repeating a stratified live subset."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import setup_logging
from alix_common.settings import AlixSettings
from projects.tutor_agent.eval import (
    LLMJudge,
    export_full_eval_dataset,
    run_evaluation,
    write_reports,
)
from projects.tutor_agent.graph import TutorAgentService
from scripts.run_tutor_demo import build_demo_pipeline


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="Ignore .env; never create HTTP clients"
    )
    parser.add_argument(
        "--chat-provider", "--provider", choices=[p.value for p in LLMProvider], default="dashscope"
    )
    parser.add_argument(
        "--judge-provider", choices=[p.value for p in LLMProvider], default="deepseek"
    )
    parser.add_argument("--online-limit", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path, help="Storage root containing datasets/ and artifacts/"
    )
    args = parser.parse_args(argv)
    if not 0 <= args.online_limit <= 300 or (args.offline and args.online_limit):
        parser.error("online-limit must be 0..300 and cannot be combined with --offline")
    # Default zero-limit mode is local too; .env is only consulted for explicitly live runs.
    settings = AlixSettings(_env_file=None) if not args.online_limit else AlixSettings()
    if args.output_dir is not None:
        settings = settings.model_copy(update={"alix_storage_dir": args.output_dir})
    setup_logging("WARNING", False)
    router = LLMClientRouter(settings) if args.online_limit else None
    chat_provider, judge_provider = (
        LLMProvider(args.chat_provider),
        LLMProvider(args.judge_provider),
    )
    if router and not all(router.is_configured(p) for p in (chat_provider, judge_provider)):
        parser.error("Both chat and judge providers must be configured for online evaluation")
    settings.ensure_storage_ready(configure_hf_env=False)
    pipeline = build_demo_pipeline()
    service = TutorAgentService(pipeline, enable_llm_tool_calling=False)
    online_service = (
        TutorAgentService(
            pipeline, router=router, provider=chat_provider, enable_llm_tool_calling=False
        )
        if router
        else None
    )
    try:
        export_full_eval_dataset(settings.datasets_dir)
        report = run_evaluation(
            service,
            online_service=online_service,
            online_judge=LLMJudge(router, judge_provider) if router else None,
            online_limit=args.online_limit,
        )
        write_reports(report, settings.artifacts_dir)
        print(
            f"{report.sample_count} items | Recall@5: {report.recall_at_5:.3f} | "
            f"citation_accuracy: {report.citation_accuracy:.3f} | "
            f"unanswerable_refusal_rate: {report.unanswerable_refusal_rate:.3f}"
        )
        print(
            f"judge_human_agreement_rate (seed calibration): {report.judge_human_agreement_rate} "
            f"| bad_cases: {sum(report.bad_case_counts.values())} | {report.elapsed_seconds:.3f}s"
        )
        print(f"Reports: {settings.artifacts_dir.name}/tutor_eval_report.json + .md")
        return (
            0
            if (
                report.recall_at_5 >= 0.85
                and report.citation_accuracy >= 0.90
                and report.unanswerable_refusal_rate >= 0.80
            )
            else 1
        )
    finally:
        service.store.client.close()
        if online_service:
            online_service.store.client.close()
        if router:
            router.close()


if __name__ == "__main__":
    raise SystemExit(main())
