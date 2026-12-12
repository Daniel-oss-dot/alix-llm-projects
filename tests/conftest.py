"""Every test starts outside the checkout, without personal runtime configuration."""

import os

import pytest


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch, tmp_path):
    # Tests may explicitly create their own .env to exercise settings precedence.
    # Inherited credentials and the checkout's ignored .env are never test inputs.
    for name in tuple(os.environ):
        if name.startswith(("ALIX_", "DASHSCOPE_", "DEEPSEEK_", "VLLM_")) or name == "HF_HOME":
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
