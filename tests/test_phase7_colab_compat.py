"""Exercise Phase 7 compatibility without package installs or a GPU."""

import ast
import json
import os
import subprocess
import sys
from collections import deque
from dataclasses import make_dataclass
from pathlib import Path
from textwrap import dedent
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, SFTConfig

from projects.feedback_finetune.benchmark import export_w8a8_int8_for_vllm
from projects.feedback_finetune.data.models import Message
from projects.feedback_finetune.training import config as training_config
from projects.feedback_finetune.training.config import (
    DPOExperimentConfig,
    RuntimeEnv,
    SFTExperimentConfig,
    pretrained_dtype_kwargs,
)
from projects.feedback_finetune.training.sft_runner import _trainer_options

COMPAT_OPTIONS = {
    "activation_checkpointing",
    "activation_checkpointing_kwargs",
    "gradient_checkpointing",
    "gradient_checkpointing_kwargs",
    "warmup_ratio",
    "warmup_steps",
    "max_length",
    "max_seq_length",
}


@pytest.mark.parametrize("checkpointing", [True, False])
def test_transformers_4_dtype_and_trainer_options(monkeypatch, tmp_path, checkpointing):
    monkeypatch.setattr(training_config.transformers, "__version__", "4.55.0")
    legacy_config = make_dataclass(
        "LegacyConfig",
        [
            "gradient_checkpointing",
            "gradient_checkpointing_kwargs",
            "warmup_ratio",
            "max_seq_length",
        ],
    )
    config = SFTExperimentConfig(run_name="legacy", gradient_checkpointing=checkpointing)
    runtime = RuntimeEnv("cpu", torch.float32, False, False, None, "none")

    assert pretrained_dtype_kwargs("auto") == {"torch_dtype": "auto"}
    options = _trainer_options(config, runtime, tmp_path, config_cls=legacy_config)
    expected = {
        "gradient_checkpointing": checkpointing,
        "warmup_ratio": config.warmup_ratio,
        "max_seq_length": config.max_length,
    }
    if checkpointing:
        expected["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    assert {key: options[key] for key in COMPAT_OPTIONS & options.keys()} == expected


@pytest.mark.parametrize(
    "config_cls, experiment_cls",
    [
        (SFTConfig, SFTExperimentConfig),
        (DPOConfig, DPOExperimentConfig),
    ],
)
def test_transformers_5_dtype_and_trainer_options(tmp_path, config_cls, experiment_cls):
    config = experiment_cls(run_name="current")
    runtime = RuntimeEnv("cpu", torch.float32, False, False, None, "none")

    assert pretrained_dtype_kwargs(torch.bfloat16) == {"dtype": torch.bfloat16}
    options = _trainer_options(config, runtime, tmp_path, config_cls=config_cls)
    assert {key: options[key] for key in COMPAT_OPTIONS & options.keys()} == {
        "activation_checkpointing": True,
        "activation_checkpointing_kwargs": {"use_reentrant": False},
        "warmup_steps": config.warmup_ratio,
        "max_length": config.max_length,
    }


@pytest.mark.parametrize("legacy_layout", [False, True])
def test_export_supports_both_llmcompressor_layouts(monkeypatch, tmp_path, legacy_layout):
    if legacy_layout:
        monkeypatch.setattr(training_config.transformers, "__version__", "4.55.0")
    compressor = ModuleType("llmcompressor")
    compressor.oneshot = Mock()
    monkeypatch.setitem(sys.modules, compressor.__name__, compressor)
    gptq = Mock()
    smoothquant = Mock()
    for module_name, symbol, modifier, legacy in (
        ("quantization", "GPTQModifier", gptq, False),
        ("smoothquant", "SmoothQuantModifier", smoothquant, False),
        ("gptq", "GPTQModifier", gptq, True),
        ("transform.smoothquant", "SmoothQuantModifier", smoothquant, True),
    ):
        name = f"llmcompressor.modifiers.{module_name}"
        module = ModuleType(name) if legacy == legacy_layout else None
        if module is not None:
            setattr(module, symbol, modifier)
        monkeypatch.setitem(sys.modules, name, module)

    def save_weights(checkpoint, *, save_compressed):
        assert save_compressed
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text("{}", encoding="utf-8")

    weights = Mock()
    weights.save_pretrained.side_effect = save_weights
    load_weights = Mock(return_value=weights)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_weights)
    tokenizer = Mock(return_value={"input_ids": [1, 2]})
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda model: tokenizer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    empty_cache = Mock()
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    records = [Mock(messages=[Message(role="user", content="Hello")])]
    output = tmp_path / "compressed"
    assert export_w8a8_int8_for_vllm("model", records, output) == output
    assert (output / "config.json").is_file()
    dtype_key = "torch_dtype" if legacy_layout else "dtype"
    load_weights.assert_called_once_with("model", **{dtype_key: "auto"})
    smoothquant.assert_called_once_with(smoothing_strength=0.8)
    gptq.assert_called_once_with(targets="Linear", scheme="W8A8", ignore=["lm_head"])
    compressor.oneshot.assert_called_once()
    assert compressor.oneshot.call_args.kwargs["recipe"] == [
        smoothquant.return_value,
        gptq.return_value,
    ]
    empty_cache.assert_called_once_with()


def test_colab_run_streams_output_and_includes_failed_command_tail(tmp_path, capsys):
    notebook_path = (
        Path(__file__).resolve().parents[1] / "notebooks/alix_phase7_colab_gpu_runner.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "source-and-packages")
    tree = ast.parse("".join(cell["source"]))
    run_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"
    )
    marker = tmp_path / "output-received"

    def record_output(line, *, end, flush):
        assert flush
        print(line, end=end, flush=flush)
        if line == "child started\n":
            marker.touch()

    namespace = {"deque": deque, "os": os, "print": record_output, "subprocess": subprocess}
    run_code = compile(ast.Module(body=[run_node], type_ignores=[]), str(notebook_path), "exec")
    exec(run_code, namespace)  # noqa: S102 - trusted notebook helper only
    run = namespace["run"]
    run([sys.executable, "-c", "print('success')"], cwd=tmp_path)
    child = dedent("""\
        import sys
        import time
        from pathlib import Path

        print("child started")
        deadline = time.monotonic() + 5
        while not Path("output-received").is_file():
            if time.monotonic() > deadline:
                raise TimeoutError("Parent did not stream the first line")
            time.sleep(0.01)
        for i in range(70):
            print(f"progress {i:02d}")
        print("child stderr", file=sys.stderr)
        raise ValueError("intentional child failure")
        """)
    with pytest.raises(RuntimeError, match="Command exited with code 1") as error:
        run([Path(sys.executable), "-c", child], cwd=tmp_path)

    output = capsys.readouterr().out
    assert output.startswith("success\nchild started\nprogress 00\n")
    assert "child stderr\nTraceback (most recent call last):" in output
    command, tail = str(error.value).split("\n", 1)
    assert sys.executable in command
    assert len(tail.splitlines()) == 60
    assert "progress 00\n" not in tail
    assert "child stderr\nTraceback (most recent call last):" in tail
    assert tail.endswith("ValueError: intentional child failure\n")
