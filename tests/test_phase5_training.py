"""Exercise the production configs and real, offline Qwen2/PEFT/TRL training."""

import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.utils import use_adapter

from projects.feedback_finetune.data import SFTRecord
from projects.feedback_finetune.training import (
    DPOExperimentConfig,
    FeedbackGenerator,
    SFTExperimentConfig,
    SweepMatrixConfig,
    dpo_runner,
    inspect_completion_loss_mask,
    load_dpo_hf_dataset,
    load_sft_hf_dataset,
    load_yaml_config,
    merge_lora_to_directory,
    resolve_runtime_env,
    run_dpo_experiment,
    run_sft_experiment,
    sft_runner,
)
from projects.feedback_finetune.training import config as training_config
from projects.feedback_finetune.training.tokenization import prepare_tiny_training_inputs

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "projects/feedback_finetune/configs"


@pytest.fixture
def offline_cpu(monkeypatch):
    def deny_network(*args, **kwargs):
        raise AssertionError("Local training attempted to open an internet connection")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def tiny_inputs(tmp_path, offline_cpu):
    return prepare_tiny_training_inputs(tmp_path / "inputs")


def test_production_yamls_expand_to_six_validated_runs():
    sft = load_yaml_config(CONFIGS / "sft_qwen25_7b_qlora.yaml", SFTExperimentConfig)
    sweep = load_yaml_config(CONFIGS / "sft_sweep_matrix.yaml", SweepMatrixConfig)
    dpo = load_yaml_config(CONFIGS / "dpo_qwen25_7b_lora.yaml", DPOExperimentConfig)
    assert sft.base_model_name_or_path == "Qwen/Qwen2.5-7B-Instruct"
    assert sft.max_length == 2048
    assert sft.completion_only_loss and sft.quantization.use_4bit
    assert sft.quantization.bnb_4bit_quant_type == "nf4"
    assert (dpo.beta, dpo.learning_rate, dpo.num_train_epochs) == (0.1, 5e-6, 1)
    assert dpo.loss_type == "sigmoid" and dpo.reference_strategy == "merge_sft"

    runs = sweep.expand_runs()
    assert [run.run_name for run in runs] == [
        "sft_baseline_r16_lr2e4_ep2",
        "sft_low_lr_5e5",
        "sft_high_lr_5e4",
        "sft_low_rank_r8",
        "sft_high_rank_r32",
        "sft_epochs_3",
    ]
    assert [
        (run.learning_rate, run.lora.r, run.lora.lora_alpha, run.num_train_epochs) for run in runs
    ] == [
        (2e-4, 16, 32, 2),
        (5e-5, 16, 32, 2),
        (5e-4, 16, 32, 2),
        (2e-4, 8, 16, 2),
        (2e-4, 32, 64, 2),
        (2e-4, 16, 32, 3),
    ]
    assert all(run.rationale for run in runs)
    assert all(run.lora.target_modules == sft.lora.target_modules for run in runs)
    with pytest.raises(ValueError, match="run names must be unique"):
        SweepMatrixConfig(matrix_name="duplicate", base_config=sft, runs=[{}, {}])
    with pytest.raises(ValueError, match="completion_only_loss"):
        SFTExperimentConfig(run_name="invalid", completion_only_loss=False)


@pytest.mark.parametrize("mps_available", [False, True])
def test_runtime_falls_back_and_guards_wandb(monkeypatch, mps_available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_available)
    monkeypatch.setenv("WANDB_API_KEY", "  ")
    config = SFTExperimentConfig(run_name="runtime")
    with pytest.warns(UserWarning, match="Using unquantized LoRA"):
        runtime = resolve_runtime_env(config)
    assert runtime.device == ("mps" if mps_available else "cpu")
    assert runtime.dtype == torch.float32
    assert not runtime.bf16 and not runtime.fp16
    assert runtime.quantization_config is None
    assert runtime.report_to == "none"

    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    config.quantization.use_4bit = False
    assert resolve_runtime_env(config).report_to == ["wandb"]
    config.use_wandb = False
    assert resolve_runtime_env(config).report_to == "none"


@pytest.mark.parametrize("has_bf16", [True, False])
def test_linux_cuda_runtime_configures_nf4(monkeypatch, has_bf16):
    monkeypatch.setattr(training_config.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: has_bf16)
    monkeypatch.setattr(training_config, "find_spec", lambda name: object())
    monkeypatch.setattr(training_config, "BitsAndBytesConfig", dict)
    runtime = resolve_runtime_env(SFTExperimentConfig(run_name="cuda", use_wandb=False))
    assert runtime.device == "cuda"
    assert runtime.bf16 is has_bf16 and runtime.fp16 is not has_bf16
    assert runtime.quantization_config == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": torch.bfloat16 if has_bf16 else torch.float16,
    }


def test_conversational_data_and_explicit_sft_mask(tiny_inputs):
    base, data = tiny_inputs
    sft_jsonl = data / "sft_train.jsonl"
    sft = load_sft_hf_dataset(sft_jsonl)
    dpo = load_dpo_hf_dataset(data / "dpo_train.jsonl")
    assert len(sft) == len(dpo) == 14
    assert set(sft.column_names) == {"prompt", "completion", "task_type", "cefr_level"}
    assert set(dpo.column_names) == {"prompt", "chosen", "rejected"}
    assert [message["role"] for message in sft[0]["prompt"]] == ["system", "user"]
    assert sft[0]["completion"][0]["role"] == "assistant"
    assert dpo[0]["chosen"][0]["content"] != dpo[0]["rejected"][0]["content"]
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    assert len(tokenizer) == 1024
    assert (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id) == (0, 1, 2)
    record = SFTRecord.model_validate_json(sft_jsonl.read_text(encoding="utf-8").splitlines()[0])
    mask = inspect_completion_loss_mask(tokenizer, record)
    prefix = tokenizer.apply_chat_template(
        sft[0]["prompt"], add_generation_prompt=True, tokenize=True, return_dict=True
    )["input_ids"]
    boundary = mask["masked_prompt_tokens"]
    assert mask["input_ids"][:boundary] == prefix
    assert mask["labels"][:boundary] == [-100] * len(prefix)
    assert all(token > 0 for token in mask["labels"][boundary:])
    assert mask["supervised_completion_tokens"] > 0
    assert mask["prompt_masked_ratio"] == boundary / mask["total_tokens"]
    clipped = inspect_completion_loss_mask(tokenizer, record, max_length=len(prefix))
    assert clipped["supervised_completion_tokens"] == 0 and clipped["prompt_masked_ratio"] == 1


def _assert_adapter(path):
    assert (path / "adapter_config.json").is_file()
    assert (path / "adapter_model.safetensors").is_file()
    assert (path / "tokenizer_config.json").is_file()


def test_two_stage_training_export_and_inference(tiny_inputs, tmp_path, monkeypatch):
    start = perf_counter()
    base, data = tiny_inputs
    shared = {
        "base_model_name_or_path": str(base),
        "device": "cpu",
        "max_steps": 2,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "warmup_ratio": 0,
        "gradient_checkpointing": False,
        "use_wandb": False,
        "quantization": {"use_4bit": False},
        "lora": {"r": 4, "lora_alpha": 8, "lora_dropout": 0},
    }
    sft_config = SFTExperimentConfig(run_name="tiny_sft", learning_rate=2e-3, **shared)
    train_sft = sft_runner.SFTTrainer.train

    def check_sft_mask(trainer, *args, **kwargs):
        source = data / "sft_train.jsonl"
        record = SFTRecord.model_validate_json(source.read_text(encoding="utf-8").splitlines()[0])
        expected = inspect_completion_loss_mask(trainer.processing_class, record)
        first = trainer.train_dataset[0]
        assert first["input_ids"] == expected["input_ids"]
        assert first["labels"] == expected["labels"]
        return train_sft(trainer, *args, **kwargs)

    monkeypatch.setattr(sft_runner.SFTTrainer, "train", check_sft_mask)
    sft_out = tmp_path / "sft"
    sft = run_sft_experiment(sft_config, data / "sft_train.jsonl", data / "sft_val.jsonl", sft_out)
    sft_adapter = sft_out / "adapter"
    _assert_adapter(sft_adapter)
    assert 0 < sft["trainable_pct"] < 25
    assert math.isfinite(sft["train_loss"]) and math.isfinite(sft["eval_loss"])
    assert sft["eval_perplexity"] == math.exp(min(sft["eval_loss"], 20))
    assert json.loads((sft_out / "sft_metrics.json").read_text()) == sft

    prompt = [{"role": "user", "content": "Give feedback: I go yesterday."}]
    other_prompt = [{"role": "user", "content": "Explain the past tense in simple English."}]
    sft_feedback = FeedbackGenerator(base, sft_adapter, device="cpu")
    inputs = sft_feedback.tokenizer.apply_chat_template(
        prompt, return_tensors="pt", return_dict=True, add_generation_prompt=True
    )
    with torch.no_grad():
        original_sft_logits = sft_feedback.model(**inputs).logits
        with sft_feedback.model.disable_adapter():
            raw_logits = sft_feedback.model(**inputs).logits
    assert not torch.equal(raw_logits, original_sft_logits)
    assert isinstance(sft_feedback.generate(prompt, max_new_tokens=8), str)
    merged_sft = merge_lora_to_directory(base, sft_adapter, tmp_path / "merged_sft", "float32")

    # Inspect each real TRL trainer immediately before stepping, then verify which weights changed.
    train_dpo = dpo_runner.DPOTrainer.train
    strategies_seen = []

    def check_reference(trainer, *args, **kwargs):
        model = trainer.model
        assert isinstance(model, PeftModel)
        assert trainer.ref_model is None
        reference = "ref" if "ref" in model.peft_config else None
        strategies_seen.append(reference)
        model.eval()
        with torch.no_grad():
            policy_logits = model(**inputs).logits
            with use_adapter(model, reference):
                reference_logits = model(**inputs).logits
        torch.testing.assert_close(policy_logits, reference_logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(reference_logits, original_sft_logits, atol=1e-6, rtol=1e-5)
        assert not torch.equal(reference_logits, raw_logits)
        snapshot = {
            name: (param.detach().clone(), param.requires_grad)
            for name, param in model.named_parameters()
        }
        assert any(trainable for _, trainable in snapshot.values())
        outcome = train_dpo(trainer, *args, **kwargs)
        changed = False
        for name, param in model.named_parameters():
            before, trainable = snapshot[name]
            if trainable:
                assert ".default." in name and "lora_" in name
                changed |= not torch.equal(param, before)
            else:
                assert not param.requires_grad and torch.equal(param, before)
        assert changed and trainer.state.global_step == 2
        return outcome

    monkeypatch.setattr(dpo_runner.DPOTrainer, "train", check_reference)
    for strategy in ("merge_sft", "peft_ref_adapter"):
        output = tmp_path / strategy
        config = DPOExperimentConfig(
            **shared,
            sft_adapter_path=str(sft_adapter),
            reference_strategy=strategy,
            learning_rate=1e-3,
        )
        metrics = run_dpo_experiment(
            config, data / "dpo_train.jsonl", data / "dpo_val.jsonl", output
        )
        adapter = output / "adapter"
        _assert_adapter(adapter)
        assert not (adapter / "ref").exists()
        assert json.loads((output / "dpo_metrics.json").read_text()) == metrics
        assert metrics["reference_strategy"] == strategy
        for key in ("train_loss", "eval_loss", "eval_rewards/margins", "eval_rewards/accuracies"):
            assert math.isfinite(metrics[key])
        assert 0 <= metrics["eval_rewards/accuracies"] <= 1
        assert all(".ref." not in name for name in load_file(adapter / "adapter_model.safetensors"))

        composed = FeedbackGenerator(base, adapter, device="cpu")
        merged_path = merge_lora_to_directory(base, adapter, output / "merged", "float32")
        merged = FeedbackGenerator(merged_path, device="cpu")
        with torch.no_grad():
            if strategy == "merge_sft":
                premerged = FeedbackGenerator(
                    merged_sft, adapter, base_is_merged_sft=True, device="cpu"
                )
                torch.testing.assert_close(
                    premerged.model(**inputs).logits, composed.model(**inputs).logits
                )
            torch.testing.assert_close(
                merged.model(**inputs).logits, composed.model(**inputs).logits, atol=1e-6, rtol=1e-5
            )
        feedback = merged.generate(prompt, max_new_tokens=12)
        assert isinstance(feedback, str) and feedback
        batch = merged.generate([prompt, other_prompt], max_new_tokens=12)
        assert batch[0] == feedback and len(batch) == 2 and all(batch)

    assert strategies_seen == [None, "ref"]
    assert perf_counter() - start < 15


def test_dpo_requires_an_existing_stage_one_adapter(tmp_path):
    path = tmp_path / "data.jsonl"
    with pytest.raises(ValueError, match="requires sft_adapter_path"):
        run_dpo_experiment(DPOExperimentConfig(), path, path, tmp_path)
    with pytest.raises(ValueError, match="SFT adapter checkpoint not found"):
        run_dpo_experiment(
            DPOExperimentConfig(sft_adapter_path=str(tmp_path)), path, path, tmp_path
        )


def _cli(script, *args, cwd):
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "WANDB_", "ALIX_", "ACCELERATE_"))
    }
    env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled")
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_cli_sweep_plan_and_two_step_sft(tmp_path):
    # A launch-directory dotenv would make the smoke run fail if it used repository settings.
    (tmp_path / ".env").write_text("ALIX_REQUIRE_MOUNTED_VOLUME=true\n", encoding="utf-8")
    plan = _cli("run_sft_train.py", "--sweep", "--dry-run-plan", cwd=tmp_path)
    assert sum(line.startswith("sft_") for line in plan.stdout.splitlines()[2:]) == 6
    picked = _cli(
        "run_sft_train.py",
        "--sweep",
        "--only-run",
        "sft_low_rank_r8",
        "--dry-run-plan",
        cwd=tmp_path,
    )
    assert "sft_low_rank_r8" in picked.stdout and "sft_high_rank_r32" not in picked.stdout
    output = tmp_path / "smoke"
    smoke = _cli("run_sft_train.py", "--tiny-smoke", "--output-dir", output, cwd=tmp_path)
    assert "Tiny SFT completed" in smoke.stdout
    _assert_adapter(output / "adapter")
    metrics = json.loads((output / "sft_metrics.json").read_text())
    assert metrics["device"] == "cpu" and metrics["report_to"] == "none"
    assert metrics["config"]["max_steps"] == 2
    exported = _cli(
        "export_merged_model.py",
        "--base-model",
        output / "tiny_inputs" / "base",
        "--adapter",
        output / "adapter",
        "--output-dir",
        output / "merged",
        cwd=tmp_path,
    )
    assert "Merged checkpoint written" in exported.stdout
    assert AutoModelForCausalLM.from_pretrained(output / "merged", local_files_only=True)
