"""Train a feedback preference adapter from a Stage-1 SFT checkpoint."""

import argparse
import os
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.run_sft_train import CONFIG_DIR, _configure_offline_smoke, _tiny_sft_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--config", type=Path, help="DPO experiment YAML")
    mode.add_argument("--tiny-smoke", action="store_true", help="Run SFT and DPO locally on CPU")
    parser.add_argument(
        "--sft-adapter", type=Path, help="Directory containing Stage-1 adapter weights"
    )
    parser.add_argument("--reference-strategy", choices=("merge_sft", "peft_ref_adapter"))
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--train-jsonl", type=Path)
    parser.add_argument("--val-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.tiny_smoke:
        if args.sft_adapter:
            parser.error("--tiny-smoke creates its own Stage-1 SFT adapter")
        _configure_offline_smoke()

    from projects.feedback_finetune.training import (
        DPOExperimentConfig,
        load_yaml_config,
        run_dpo_experiment,
        run_sft_experiment,
    )

    if args.tiny_smoke:
        from projects.feedback_finetune.training.tokenization import prepare_tiny_training_inputs

        context = nullcontext(args.output_dir) if args.output_dir else TemporaryDirectory()
        with context as directory:
            output = Path(directory)
            base, data = prepare_tiny_training_inputs(output / "tiny_inputs")
            sft_output = output / "tiny_inputs" / "sft"
            sft = _tiny_sft_config(base, "sft_tiny_smoke")
            run_sft_experiment(sft, data / "sft_train.jsonl", data / "sft_val.jsonl", sft_output)
            config = DPOExperimentConfig(
                run_name="dpo_tiny_smoke",
                base_model_name_or_path=str(base),
                sft_adapter_path=str(sft_output / "adapter"),
                reference_strategy=args.reference_strategy or "merge_sft",
                max_length=sft.max_length,
                max_steps=2,
                per_device_train_batch_size=1,
                per_device_eval_batch_size=1,
                gradient_accumulation_steps=1,
                learning_rate=1e-3,
                warmup_ratio=0,
                gradient_checkpointing=False,
                device="cpu",
                use_wandb=False,
                lora=sft.lora,
                quantization=sft.quantization,
            )
            metrics = run_dpo_experiment(
                config, data / "dpo_train.jsonl", data / "dpo_val.jsonl", output
            )
        print(
            f"Tiny DPO completed ({config.reference_strategy}) | eval_loss={metrics['eval_loss']:.4f}"
        )
        if args.output_dir:
            print(f"Artifacts written to {args.output_dir}")
        return 0

    config = load_yaml_config(
        args.config or CONFIG_DIR / "dpo_qwen25_7b_lora.yaml", DPOExperimentConfig
    )
    config = DPOExperimentConfig.model_validate(
        {
            **config.model_dump(),
            "sft_adapter_path": str(args.sft_adapter)
            if args.sft_adapter
            else config.sft_adapter_path,
            "reference_strategy": args.reference_strategy or config.reference_strategy,
        }
    )
    if not config.sft_adapter_path:
        parser.error("Specify --sft-adapter or set sft_adapter_path in the YAML")
    storage = Path(os.environ.get("ALIX_STORAGE_DIR", "storage"))
    data = args.dataset_dir or storage / "datasets/feedback_finetune"
    train = args.train_jsonl or data / "dpo_train.jsonl"
    val = args.val_jsonl or data / "dpo_val.jsonl"
    target = args.output_dir or storage / "artifacts/feedback_finetune" / config.run_name
    run_dpo_experiment(config, train, val, target)
    print(f"Artifacts written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
