"""Generate held-out feedback, prepare a blind review pack, or score its votes."""

import argparse
import gc
import json
import os
from collections.abc import Sequence
from pathlib import Path

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.settings import AlixSettings
from projects.feedback_finetune.data.models import EvalTestRecord
from projects.feedback_finetune.evaluation import (
    BlindPairPublic,
    BlindVoteRecord,
    GenerationOutputRecord,
    PositionSwappedLLMJudge,
    compare_model_formats,
    create_double_blind_pack,
    evaluate_format_compliance,
    generate_predictions_via_api_or_local,
    score_blind_votes,
)
from projects.feedback_finetune.evaluation.format_eval import read_jsonl, write_jsonl

TAGS = ("base", "sft", "dpo")


def _write_report(output, name, report):
    output.mkdir(parents=True, exist_ok=True)
    path = output / name
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(path)


def _judge(public, key, output, model):
    router = LLMClientRouter(AlixSettings(_env_file=None))
    try:
        if not router.is_configured(LLMProvider.DEEPSEEK):
            raise ValueError("Set DEEPSEEK_API_KEY in the environment to run the judge")
        judge = PositionSwappedLLMJudge(router, model=model)
        votes = [judge.judge_pair(pair) for pair in read_jsonl(public, BlindPairPublic)]
    finally:
        router.close()
    write_jsonl(output / "judge_votes.jsonl", votes)
    report = score_blind_votes(votes, json.loads(key.read_text(encoding="utf-8")))
    _write_report(output, "judge_preference_report.json", report)


def _predictions(args, tag, records):
    model = getattr(args, f"{tag}_model")
    endpoint = getattr(args, f"{tag}_endpoint")
    adapter = getattr(args, f"{tag}_adapter", None)
    if endpoint and (not model or adapter):
        raise ValueError(f"--{tag}-endpoint requires --{tag}-model and no local adapter flag")
    if not (model or adapter):
        if args.predictions_dir is None:
            raise ValueError(f"Provide predictions or a checkpoint/endpoint for {tag}")
        outputs = read_jsonl(args.predictions_dir / f"{tag}_outputs.jsonl", GenerationOutputRecord)
        if any(out.model_tag != tag for out in outputs):
            raise ValueError(f"All records in {tag}_outputs.jsonl must carry the {tag} tag")
        return outputs
    if endpoint:
        key_name = getattr(args, f"{tag}_api_key_env")
        api_key = os.environ.get(key_name)
        if not api_key and key_name != "VLLM_API_KEY":
            raise ValueError(f"Set {key_name} in the environment")
        return generate_predictions_via_api_or_local(
            records,
            tag,
            args.output_dir,
            base_url=endpoint,
            model=model,
            api_key=api_key or "EMPTY",
            max_tokens=args.max_tokens,
        )
    if not model and (not args.base_model or args.base_endpoint):
        raise ValueError(f"Provide --{tag}-model or a local --base-model for the {tag} adapter")
    import torch

    from projects.feedback_finetune.training.inference import FeedbackGenerator

    generator = None
    try:
        generator = FeedbackGenerator(
            model or args.base_model,
            adapter,
            sft_adapter_path=args.dpo_sft_parent if tag == "dpo" else None,
            torch_dtype=args.torch_dtype,
            device=args.device,
        )
        return generate_predictions_via_api_or_local(
            records,
            tag,
            args.output_dir,
            generator=generator,
            batch_size=args.batch_size,
            max_tokens=args.max_tokens,
        )
    finally:
        del generator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser(
        "run", help="Generate or load predictions, compare formats, and make a pack"
    )
    run.add_argument("--eval-jsonl", type=Path, required=True)
    run.add_argument("--predictions-dir", type=Path, help="Read existing <tag>_outputs.jsonl")
    for tag in TAGS:
        run.add_argument(f"--{tag}-model", help="Checkpoint path/ID or server-side model name")
        run.add_argument(f"--{tag}-endpoint", help="OpenAI-compatible API root, including /v1")
        run.add_argument(f"--{tag}-api-key-env", default="VLLM_API_KEY")
        if tag != "base":
            run.add_argument(f"--{tag}-adapter", type=Path)
    run.add_argument(
        "--dpo-sft-parent", type=Path, help="Override the DPO adapter's recorded parent"
    )
    run.add_argument("--device")
    run.add_argument(
        "--torch-dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto"
    )
    run.add_argument("--batch-size", type=int, default=4)
    run.add_argument("--max-tokens", type=int, default=512)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument(
        "--judge", action="store_true", help="Also send blinded pairs to the judge API"
    )
    run.add_argument("--judge-model", default="deepseek-chat")

    judge = modes.add_parser("judge", help="Run the position-swapped judge on an existing pack")
    judge.add_argument("--blind-sheet", type=Path, required=True)
    judge.add_argument("--blind-key", type=Path, required=True)
    judge.add_argument("--judge-model", default="deepseek-chat")

    score = modes.add_parser("score", help="Score one reviewer's exported votes.jsonl")
    score.add_argument("--votes", type=Path, required=True)
    score.add_argument("--blind-key", type=Path, required=True)
    score.add_argument(
        "--blind-sheet", type=Path, help="Resolve trusted task tags for imported votes"
    )
    for mode in (run, judge, score):
        mode.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        if args.mode == "judge":
            _judge(args.blind_sheet, args.blind_key, args.output_dir, args.judge_model)
        elif args.mode == "score":
            votes = read_jsonl(args.votes, BlindVoteRecord)
            key = json.loads(args.blind_key.read_text(encoding="utf-8"))
            if args.blind_sheet:
                tasks = {
                    row.blind_id: row.task_type
                    for row in read_jsonl(args.blind_sheet, BlindPairPublic)
                }
                votes = [
                    vote.model_copy(update={"task_type": tasks[vote.blind_id]}) for vote in votes
                ]
            _write_report(
                args.output_dir, "human_preference_report.json", score_blind_votes(votes, key)
            )
        else:
            if args.max_tokens < 1 or args.batch_size < 1:
                parser.error("Batch size and token limit must be positive")
            records = read_jsonl(args.eval_jsonl, EvalTestRecord)
            if not records or len({record.sample_id for record in records}) != len(records):
                parser.error("Provide a nonempty held-out set with unique sample IDs")
            outputs = {}
            reports = {}
            for tag in TAGS:
                outputs[tag] = _predictions(args, tag, records)
                reports[tag] = evaluate_format_compliance(outputs[tag], records)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "format_eval_report.json").write_text(
                json.dumps(
                    {tag: report.model_dump(mode="json") for tag, report in reports.items()},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (args.output_dir / "format_eval_report.md").write_text(
                compare_model_formats(reports),
                encoding="utf-8",
            )
            public, key, ui = create_double_blind_pack(
                outputs["sft"], outputs["dpo"], records, args.output_dir, seed=args.seed
            )
            print(ui)
            if args.judge:
                _judge(public, key, args.output_dir, args.judge_model)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Feedback evaluation failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
