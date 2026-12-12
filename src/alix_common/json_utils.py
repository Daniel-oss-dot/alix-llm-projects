"""Normalize LLM JSON envelopes without repairing or relaxing their contents."""

import re


def strip_json_fences(text: str) -> str:
    """Remove one enclosing Markdown fence, optionally tagged as JSON."""
    stripped = text.strip()
    match = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return match[1].strip() if match else stripped
