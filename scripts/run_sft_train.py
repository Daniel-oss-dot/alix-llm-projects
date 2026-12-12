"""Train a completion-only feedback adapter or run the SFT ablation matrix."""

import argparse
import os
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

CONFIG_DIR = Path(__file__).resolve().parents[1] / "projects/feedback_finetune/configs"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", type=Path, help="SFT experiment YAML")
    mode.add_argument("--sweep", nargs="?", type=Path, const=CONFIG_DIR / "sft_sweep_matrix.yaml")
    mode.add_argument("--tiny-smoke", action="store_true", help="Run two CPU steps on offline data")
    parser.add_argument(
        "--dry-run-plan", action="store_true", help="Print the sweep without training"
    )
    parser.add_argument("--only-run", help="Select one run from the sweep")
    parser.add_argument("--run-name", help="Override the name of a single run")
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--val-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if (args.dry_run_plan or args.only_run) and args.sweep is None:
        parser.error("--dry-run-plan and --only-run require --sweep")
    if args.run_name and args.sweep is not None:
        parser.error("--run-name applies to a single experiment")

    if args.tiny_smoke:
        _configure_offline_smoke()

    from projects.feedback_finetune.training import (
        SFTExperimentConfig,
        SweepMatrixConfig,
        load_yaml_config,
        run_sft_experiment,
        run_sft_sweep,
    )

    if args.tiny_smoke:
        from projects.feedback_finetune.training.tokenization import prepare_tiny_training_inputs

        context = nullcontext(args.output_dir) if args.output_dir else TemporaryDirectory()
        with context as directory:
            output = Path(directory)
            base, data = prepare_tiny_training_inputs(output / "tiny_inputs")
            config = _tiny_sft_config(base, args.run_name or "sft_tiny_smoke")
            metrics = run_sft_experiment(
                config, data / "sft_train.jsonl", data / "sft_val.jsonl", output
            )
        print(f"Tiny SFT completed | eval_loss={metrics['eval_loss']:.4f}")
        if args.output_dir:
            print(f"Artifacts written to {args.output_dir}")
        return 0

    storage = Path(os.environ.get("ALIX_STORAGE_DIR", "storage"))
    data = args.dataset_dir or storage / "datasets/feedback_finetune"
    train = args.train_jsonl or data / "sft_train.jsonl"
    val = args.val_jsonl or data / "sft_val.jsonl"
    artifacts = storage / "artifacts/feedback_finetune"
    if args.sweep is not None:
        matrix = load_yaml_config(args.sweep, SweepMatrixConfig)
        runs = [run for run in matrix.expand_runs() if args.only_run in (None, run.run_name)]
        if not runs:
            parser.error(f"Unknown sweep run: {args.only_run}")
        if args.dry_run_plan:
            print(matrix.matrix_name)
            print(f"{'Run':32} {'LR':>8} {'Rank':>4} {'Alpha':>5} {'Epochs':>6}  Rationale")
            for run in runs:
                print(
                    f"{run.run_name:32} {run.learning_rate:8.1g} {run.lora.r:4} "
                    f"{run.lora.lora_alpha:5} {run.num_train_epochs:6g}  {run.rationale}"
                )
        else:
            target = args.output_dir or artifacts / matrix.matrix_name
            run_sft_sweep(matrix, train, val, target, only_run=args.only_run)
            print(f"Artifacts written to {target}")
    else:
        config = load_yaml_config(
            args.config or CONFIG_DIR / "sft_qwen25_7b_qlora.yaml", SFTExperimentConfig
        )
        if args.run_name:
            config = SFTExperimentConfig.model_validate(
                {**config.model_dump(), "run_name": args.run_name}
            )
        target = args.output_dir or artifacts / config.run_name
        run_sft_experiment(config, train, val, target)
        print(f"Artifacts written to {target}")
    return 0


def _configure_offline_smoke() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch

    torch.set_num_threads(1)


def _tiny_sft_config(base: Path, run_name: str):
    from projects.feedback_finetune.training import SFTExperimentConfig

    return SFTExperimentConfig(
        run_name=run_name,
        base_model_name_or_path=str(base),
        max_length=2048,
        max_steps=2,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-3,
        warmup_ratio=0,
        gradient_checkpointing=False,
        device="cpu",
        use_wandb=False,
        lora={"r": 4, "lora_alpha": 8, "lora_dropout": 0},
        quantization={"use_4bit": False},
    )


if __name__ == "__main__":
    raise SystemExit(main())
