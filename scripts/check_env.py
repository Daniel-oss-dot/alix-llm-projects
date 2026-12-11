"""Validate storage and optionally send small, billable provider health checks."""

import argparse
import shutil
import sys
from collections.abc import Sequence

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import setup_logging
from alix_common.settings import StorageNotMountedError, get_settings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ping-llm",
        action="store_true",
        help="Send a chat request to each configured cloud provider",
    )
    args = parser.parse_args(argv)
    try:
        settings = get_settings()
    except ValueError as exc:
        # Pydantic's full error representation may contain secret input values.
        print(f"Configuration check failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    try:
        setup_logging(settings.alix_log_level, settings.alix_log_json)
        storage_dir = settings.ensure_storage_ready()
        free_bytes = shutil.disk_usage(storage_dir).free
    except (StorageNotMountedError, OSError, ValueError) as exc:
        print(f"Storage/environment check failed: {exc}", file=sys.stderr)
        return 1

    print(f"Storage: {storage_dir}")
    for label, path in (
        ("Datasets", settings.datasets_dir),
        ("Milvus", settings.milvus_dir),
        ("Hugging Face cache", settings.hf_cache_dir),
        ("Artifacts", settings.artifacts_dir),
        ("Logs", settings.storage_logs_dir),
    ):
        print(f"{label}: {path}")
    print(f"Free disk space: {free_bytes / (1024**3):.2f} GiB")

    router = LLMClientRouter(settings)
    all_ok = True
    try:
        for provider in (LLMProvider.DASHSCOPE, LLMProvider.DEEPSEEK):
            configured = router.is_configured(provider)
            print(
                f"{provider.value.upper()}_API_KEY: "
                f"{'configured (********)' if configured else 'not configured'}"
            )
            if args.ping_llm and configured:
                result = router.ping_provider(provider)
                status = "OK" if result["ok"] else "FAILED"
                print(
                    f"{provider.value}: {status}; model={result['model']}; "
                    f"latency_ms={result['latency_ms']}; {result['detail']}"
                )
                all_ok = all_ok and result["ok"]
    finally:
        router.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
