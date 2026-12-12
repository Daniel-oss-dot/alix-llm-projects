"""Compare native HF, vLLM continuous batching, and vLLM W8A8 INT8 serving."""

import argparse
import asyncio
import gc
import os
import signal
import socket
import subprocess
import time
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

import httpx

from projects.feedback_finetune.benchmark import (
    benchmark_hf_native,
    benchmark_openai_streaming_endpoint,
    build_vllm_serve_command,
    compare_serving_runs,
    export_w8a8_int8_for_vllm,
    write_benchmark_reports,
)
from projects.feedback_finetune.data.models import EvalTestRecord, SFTRecord
from projects.feedback_finetune.evaluation.format_eval import read_jsonl

SERVED_NAME = "alix-feedback"


def _stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    # The CLI may exit before engine worker children in its process group.
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.25)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


@contextmanager
def _serve(checkpoint, precision, args, log_path, api_key):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    command = build_vllm_serve_command(
        checkpoint,
        precision=precision,
        port=args.port,
        served_model_name=SERVED_NAME,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=not args.disable_prefix_caching,
        max_model_len=args.max_model_len,
    )
    base_url = f"http://127.0.0.1:{args.port}/v1"
    env = {**os.environ, "VLLM_API_KEY": api_key}
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            with httpx.Client(
                timeout=2.0, trust_env=False, headers={"Authorization": f"Bearer {api_key}"}
            ) as client:
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        response = client.get(f"{base_url}/models")
                        response.raise_for_status()
                        if any(row["id"] == SERVED_NAME for row in response.json()["data"]):
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError(f"vLLM did not become ready. See {log_path}")
            yield base_url
        finally:
            _stop_server(process)


async def _hf_runs(args, records, options):
    import torch

    from projects.feedback_finetune.training.inference import FeedbackGenerator

    dtype = "bfloat16" if args.precision == "bf16" else "float16"
    generator = FeedbackGenerator(args.checkpoint, device=args.device, torch_dtype=dtype)
    try:
        return [
            await benchmark_hf_native(records, generator=generator, concurrency=level, **options)
            for level in args.concurrency
        ]
    finally:
        del generator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


async def _collect_runs(args, records, api_key):
    options = {
        "warmup_requests": args.warmup_requests,
        "validate_format": not args.skip_format,
        "max_tokens": args.max_tokens,
    }
    tokenizer = None
    if args.checkpoint or args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.checkpoint)
    runs = [] if args.skip_hf else await _hf_runs(args, records, options)
    serving = [
        (
            args.vllm_url,
            args.vllm_model,
            args.checkpoint,
            args.precision,
            f"vLLM {args.precision.upper()}",
            "vllm_unquantized.log",
        ),
    ]
    if args.int8_url or args.int8_checkpoint:
        serving.append(
            (
                args.int8_url,
                args.int8_model,
                args.int8_checkpoint,
                "int8",
                "vLLM INT8",
                "vllm_int8.log",
            )
        )
    for url, model, checkpoint, precision, label, log in serving:
        context = (
            nullcontext(url)
            if url
            else _serve(checkpoint, precision, args, args.output_dir / log, api_key)
        )
        with context as base_url:
            for level in args.concurrency:
                run = await benchmark_openai_streaming_endpoint(
                    records,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                    backend_label=label,
                    concurrency=level,
                    tokenizer=tokenizer,
                    timeout=args.request_timeout,
                    **options,
                )
                runs.append(run)
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", help="Merged checkpoint for HF and managed vLLM")
    parser.add_argument("--int8-checkpoint", type=Path, help="W8A8 checkpoint for managed vLLM")
    parser.add_argument(
        "--calibration-jsonl", type=Path, help="Export INT8 from SFT training chats"
    )
    parser.add_argument("--calibration-samples", type=int, default=512)
    parser.add_argument("--vllm-url", help="Use an existing OpenAI-compatible endpoint")
    parser.add_argument("--vllm-model", default=SERVED_NAME)
    parser.add_argument("--int8-url", help="Use an existing INT8 endpoint")
    parser.add_argument("--int8-model", default=SERVED_NAME)
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--tokenizer", help="Tokenizer for streams without usage counters")
    parser.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--warmup-requests", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device")
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--sla-p95-ms", type=float, default=3000)
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--skip-format", action="store_true")
    args = parser.parse_args(argv)
    if not args.checkpoint and (not args.vllm_url or not args.skip_hf):
        parser.error("Provide --checkpoint or pair --vllm-url with --skip-hf")
    if args.calibration_jsonl and (
        not args.checkpoint or not args.int8_checkpoint or args.int8_url
    ):
        parser.error("Calibration requires --checkpoint and a local --int8-checkpoint output")
    if args.int8_url and args.int8_checkpoint:
        parser.error("Choose a managed INT8 checkpoint or an INT8 URL")
    if (not args.vllm_url and args.vllm_model != SERVED_NAME) or (
        not args.int8_url and args.int8_model != SERVED_NAME
    ):
        parser.error("External model name flags require their corresponding endpoint URL")
    if (
        min(args.concurrency) < 1
        or len(set(args.concurrency)) != len(args.concurrency)
        or min(args.max_tokens, args.max_model_len, args.calibration_samples) < 1
        or (args.warmup_requests is not None and args.warmup_requests < 0)
        or min(args.request_timeout, args.startup_timeout, args.sla_p95_ms) <= 0
    ):
        parser.error(
            "Use distinct positive concurrency levels and positive limits (warmup can be zero)"
        )

    try:
        records = read_jsonl(args.eval_jsonl, EvalTestRecord)
        if not records or len({record.sample_id for record in records}) != len(records):
            parser.error("Provide a nonempty held-out set with unique sample IDs")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.calibration_jsonl:
            export_w8a8_int8_for_vllm(
                args.checkpoint,
                read_jsonl(args.calibration_jsonl, SFTRecord),
                args.int8_checkpoint,
                num_calibration_samples=args.calibration_samples,
                max_seq_length=args.max_model_len,
                torch_dtype="bfloat16" if args.precision == "bf16" else "float16",
            )
            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        api_key = os.environ.get(args.api_key_env, "EMPTY")
        runs = asyncio.run(_collect_runs(args, records, api_key))
        by_level = {
            level: [row for row in runs if row.concurrency == level] for level in args.concurrency
        }
        comparisons = [
            compare_serving_runs(baseline, candidate, args.sla_p95_ms)
            for group in by_level.values()
            for index, candidate in enumerate(group)
            for baseline in group[:index]
        ]
        md_path, _ = write_benchmark_reports(
            args.output_dir,
            runs,
            comparisons,
            configuration={
                "concurrency": args.concurrency,
                "warmup_requests_per_run": (
                    min(4, len(records)) if args.warmup_requests is None else args.warmup_requests
                ),
                "max_output_tokens": args.max_tokens,
                "managed_max_model_len": args.max_model_len,
                "managed_prefix_caching": not args.disable_prefix_caching,
                "managed_gpu_memory_utilization": args.gpu_memory_utilization,
                "format_validation": not args.skip_format,
            },
        )
    except (ValueError, OSError, RuntimeError, ExceptionGroup) as exc:
        causes = exc.exceptions if isinstance(exc, ExceptionGroup) else (exc,)
        parser.exit(1, "Serving benchmark failed: " + "; ".join(map(str, causes)) + "\n")
    print(md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
