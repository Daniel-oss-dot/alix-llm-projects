"""Export a standalone Hugging Face checkpoint for Transformers or vLLM."""

import argparse
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model", required=True, help="Base checkpoint path or Hugging Face ID"
    )
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parent = parser.add_mutually_exclusive_group()
    parent.add_argument(
        "--sft-adapter", type=Path, help="Override the merged-SFT adapter's parent path"
    )
    parent.add_argument(
        "--base-is-merged-sft", action="store_true", help="Use premerged SFT weights"
    )
    parser.add_argument(
        "--torch-dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto"
    )
    args = parser.parse_args(argv)

    from projects.feedback_finetune.training import merge_lora_to_directory

    target = merge_lora_to_directory(
        args.base_model,
        args.adapter,
        args.output_dir,
        args.torch_dtype,
        sft_adapter_path=args.sft_adapter,
        base_is_merged_sft=args.base_is_merged_sft,
    )
    print(f"Merged checkpoint written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
