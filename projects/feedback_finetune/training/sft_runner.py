"""Completion-only supervised fine-tuning and sequential SFT ablations."""

import inspect
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import transformers
from peft import prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, set_seed
from trl import SFTConfig, SFTTrainer

from .config import (
    ExperimentConfig,
    RuntimeEnv,
    SFTExperimentConfig,
    SweepMatrixConfig,
    pretrained_dtype_kwargs,
    resolve_runtime_env,
)
from .inference import load_tokenizer
from .tokenization import load_sft_hf_dataset


def _load_training_base(config: ExperimentConfig, runtime: RuntimeEnv, *, dtype=None):
    options = pretrained_dtype_kwargs(dtype or runtime.dtype)
    if runtime.quantization_config is not None:
        rank = int(os.environ.get("LOCAL_RANK", "-1"))
        options.update(
            quantization_config=runtime.quantization_config,
            device_map={"": torch.cuda.current_device() if rank < 0 else rank},
        )
    model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path, **options)
    if runtime.quantization_config is not None:
        # TRL/Transformers enables checkpointing with its own selected settings.
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        if config.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model


def _trainer_options(
    config: ExperimentConfig, runtime: RuntimeEnv, output_dir: Path, config_cls=SFTConfig
) -> dict:
    fields = config_cls.__dataclass_fields__
    options = {
        **config.model_dump(
            include={
                "run_name",
                "num_train_epochs",
                "max_steps",
                "per_device_train_batch_size",
                "per_device_eval_batch_size",
                "gradient_accumulation_steps",
                "learning_rate",
                "lr_scheduler_type",
                "seed",
            }
        ),
        "output_dir": str(output_dir),
        "bf16": runtime.bf16,
        "fp16": runtime.fp16,
        "use_cpu": runtime.device == "cpu",
        "report_to": runtime.report_to,
        "dataloader_pin_memory": runtime.device == "cuda",
        "disable_tqdm": True,
    }
    checkpointing = (
        "activation_checkpointing"
        if "activation_checkpointing" in fields
        else "gradient_checkpointing"
    )
    options[checkpointing] = config.gradient_checkpointing
    checkpointing_kwargs = f"{checkpointing}_kwargs"
    if config.gradient_checkpointing and checkpointing_kwargs in fields:
        options[checkpointing_kwargs] = {"use_reentrant": False}

    if "warmup_ratio" in fields and int(transformers.__version__.split(".")[0]) < 5:
        options["warmup_ratio"] = config.warmup_ratio
    else:
        # Transformers 5 interprets fractional warmup_steps as a ratio.
        options["warmup_steps"] = config.warmup_ratio

    if "max_length" in fields:
        options["max_length"] = config.max_length
    elif "max_seq_length" in fields:
        options["max_seq_length"] = config.max_length
    return options


def _trainer_tokenizer_kwargs(trainer_cls, tokenizer) -> dict:
    parameters = inspect.signature(trainer_cls.__init__).parameters
    key = "processing_class" if "processing_class" in parameters else "tokenizer"
    return {key: tokenizer}


def trainable_parameter_summary(model) -> dict:
    trainable, total = model.get_nb_trainable_parameters()
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100.0 * trainable / total,
    }


@contextmanager
def _wandb_scope(config: ExperimentConfig, runtime: RuntimeEnv):
    if runtime.report_to == "none":
        yield
        return

    import wandb

    previous_project = os.environ.get("WANDB_PROJECT")
    previous_run = wandb.run
    os.environ["WANDB_PROJECT"] = config.wandb_project
    try:
        yield
    finally:
        try:
            if previous_run is None and wandb.run is not None:
                wandb.finish()
        finally:
            if previous_project is None:
                os.environ.pop("WANDB_PROJECT", None)
            else:
                os.environ["WANDB_PROJECT"] = previous_project


def _check_prepared_splits(trainer) -> None:
    if not len(trainer.train_dataset) or not len(trainer.eval_dataset):
        raise ValueError("A training split has no usable completions. Increase max_length.")


def _run_metadata(config: ExperimentConfig, runtime: RuntimeEnv, trainer) -> dict:
    return {
        "run_name": config.run_name,
        "device": runtime.device,
        "dtype": str(trainer.model.dtype).removeprefix("torch."),
        "use_4bit": runtime.quantization_config is not None,
        "report_to": runtime.report_to,
        "wandb_project": config.wandb_project,
        "config": config.model_dump(mode="json"),
        **trainable_parameter_summary(trainer.model),
    }


def _write_json(path: Path, data: dict) -> None:
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_sft_experiment(
    config: SFTExperimentConfig, train_jsonl: Path, val_jsonl: Path, output_dir: Path
) -> dict:
    fields = SFTConfig.__dataclass_fields__
    if "completion_only_loss" not in fields:
        raise RuntimeError("Install trl>=0.16.0 for conversational completion_only_loss")
    eval_strategy = "eval_strategy" if "eval_strategy" in fields else "evaluation_strategy"
    output_dir = Path(output_dir)
    train_dataset = load_sft_hf_dataset(train_jsonl)
    eval_dataset = load_sft_hf_dataset(val_jsonl)
    runtime = resolve_runtime_env(config)
    set_seed(config.seed)
    tokenizer = load_tokenizer(config.base_model_name_or_path)
    model = _load_training_base(config, runtime)
    args = SFTConfig(
        **_trainer_options(config, runtime, output_dir, config_cls=SFTConfig),
        **{eval_strategy: "steps"},
        completion_only_loss=config.completion_only_loss,
        save_strategy="steps",
        logging_steps=config.logging_steps,
        eval_steps=config.eval_steps,
        save_steps=config.save_steps,
        weight_decay=config.weight_decay,
    )
    with _wandb_scope(config, runtime):
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            **_trainer_tokenizer_kwargs(SFTTrainer, tokenizer),
            peft_config=config.lora.to_peft_config(),
        )
        _check_prepared_splits(trainer)
        metrics = _run_metadata(config, runtime, trainer)
        train = trainer.train()
        evaluation = trainer.evaluate()
        perplexity = math.exp(min(evaluation["eval_loss"], 20.0))
        trainer.log({"eval_perplexity": perplexity})
        metrics.update(train.metrics)
        metrics.update(evaluation)
        metrics["eval_perplexity"] = perplexity
        trainer.save_model(str(output_dir / "adapter"))
        if trainer.is_world_process_zero():
            _write_json(output_dir / "sft_metrics.json", metrics)
        trainer.accelerator.wait_for_everyone()
    return metrics


def run_sft_sweep(
    matrix: SweepMatrixConfig,
    train_jsonl: Path,
    val_jsonl: Path,
    output_dir: Path,
    *,
    only_run: str | None = None,
) -> dict[str, dict]:
    runs = [run for run in matrix.expand_runs() if only_run is None or run.run_name == only_run]
    if not runs:
        raise ValueError(f"Unknown sweep run: {only_run}")
    return {
        run.run_name: run_sft_experiment(
            run, train_jsonl, val_jsonl, Path(output_dir) / run.run_name
        )
        for run in runs
    }
