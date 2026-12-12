"""Build audited learner-feedback datasets and export them to configured storage."""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.settings import AlixSettings
from projects.feedback_finetune.data import (
    build_feedback_dataset,
    write_feedback_dataset,
    write_previews,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", choices=("hf", "offline"), default="hf")
    source.add_argument("--offline", action="store_const", const="offline", dest="source")
    parser.add_argument("--sft-total", type=int, default=5000)
    parser.add_argument("--dpo-total", type=int, default=1200)
    parser.add_argument("--eval-total", type=int, default=100)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--distill-limit", type=int, default=0)
    parser.add_argument("--distill-provider", choices=("deepseek", "dashscope"), default="deepseek")
    parser.add_argument(
        "--storage-dir", "--output-dir", type=Path, help="Storage root containing datasets/"
    )
    parser.add_argument(
        "--preview-dir", type=Path, help="Export synthetic Git previews here (offline only)"
    )
    args = parser.parse_args(argv)
    if args.distill_limit < 0 or (args.source == "offline" and args.distill_limit):
        parser.error("distill-limit must be nonnegative and requires --source hf")
    if args.preview_dir is not None and args.source != "offline":
        parser.error("Only --source offline can export Git previews")
    settings = AlixSettings(_env_file=None) if args.source == "offline" else AlixSettings()
    if args.storage_dir is not None:
        settings = settings.model_copy(update={"alix_storage_dir": args.storage_dir})
    provider = LLMProvider(args.distill_provider)
    router = LLMClientRouter(settings) if args.distill_limit else None
    try:
        if router and not router.is_configured(provider):
            parser.error(f"{provider.value} credentials are required for distillation")
        settings.ensure_storage_ready(configure_hf_env=args.source == "hf")
        result = build_feedback_dataset(
            source=args.source,
            sft_total=args.sft_total,
            dpo_total=args.dpo_total,
            eval_total=args.eval_total,
            seed=args.seed,
            distill_limit=args.distill_limit,
            distill_provider=provider,
            router=router,
            cache_dir=str(Path(os.environ["HF_HOME"]) / "datasets")
            if args.source == "hf"
            else None,
        )
        if args.preview_dir is not None:
            write_previews(result, args.preview_dir)
        target = write_feedback_dataset(result, settings.datasets_dir)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Feedback build failed: {exc}\n")
    finally:
        if router:
            router.close()
    print(
        f"SFT {len(result.sft_train)}/{len(result.sft_val)} | "
        f"DPO {len(result.dpo_train)}/{len(result.dpo_val)} | evaluation {len(result.eval_test)}"
    )
    print(
        f"Leakage audit passed | max held-out Jaccard {result.report.leakage['max_eval_jaccard']:.4f}"
    )
    print(f"Artifacts written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
