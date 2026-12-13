"""Validated experiment settings and training hardware resolution."""

import os
import sys
import warnings
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch
import transformers
import yaml
from peft import LoraConfig, TaskType
from pydantic import BaseModel, ConfigDict, Field, model_validator
from transformers import BitsAndBytesConfig

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def pretrained_dtype_kwargs(dtype_value) -> dict:
    if int(transformers.__version__.split(".")[0]) >= 5:
        return {"dtype": dtype_value}
    return {"torch_dtype": dtype_value}


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoRASettings(Settings):
    r: int = Field(16, gt=0)
    lora_alpha: int = Field(32, gt=0)
    lora_dropout: float = Field(0.05, ge=0, lt=1)
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        min_length=1,
    )

    def to_peft_config(self) -> LoraConfig:
        return LoraConfig(task_type=TaskType.CAUSAL_LM, **self.model_dump())


class QuantizationSettings(Settings):
    use_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"


class ExperimentConfig(Settings):
    run_name: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    base_model_name_or_path: str = Field(DEFAULT_MODEL, min_length=1)
    max_length: int = Field(2048, ge=2)
    max_steps: int = Field(-1, ge=-1)
    lr_scheduler_type: str = "cosine"
    gradient_checkpointing: bool = True
    seed: int = 42
    wandb_project: str = "alix-feedback-finetune"
    use_wandb: bool = True
    device: Literal["auto", "cpu"] = "auto"
    lora: LoRASettings = Field(default_factory=LoRASettings)
    quantization: QuantizationSettings = Field(default_factory=QuantizationSettings)

    @model_validator(mode="after")
    def validate_max_steps(self):
        if self.max_steps == 0:
            raise ValueError("max_steps must be -1 or positive")
        return self


class SFTExperimentConfig(ExperimentConfig):
    num_train_epochs: float = Field(2.0, gt=0)
    per_device_train_batch_size: int = Field(4, gt=0)
    per_device_eval_batch_size: int = Field(4, gt=0)
    gradient_accumulation_steps: int = Field(4, gt=0)
    learning_rate: float = Field(2e-4, gt=0)
    warmup_ratio: float = Field(0.05, ge=0, lt=1)
    weight_decay: float = Field(0.01, ge=0)
    logging_steps: int = Field(10, gt=0)
    eval_steps: int = Field(50, gt=0)
    save_steps: int = Field(100, gt=0)
    completion_only_loss: Literal[True] = True
    rationale: str = ""


class DPOExperimentConfig(ExperimentConfig):
    run_name: str = Field("dpo_qwen25_7b_beta01_lr5e6", pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
    sft_adapter_path: str | None = None
    reference_strategy: Literal["merge_sft", "peft_ref_adapter"] = "merge_sft"
    beta: float = Field(0.1, gt=0)
    loss_type: str = "sigmoid"
    num_train_epochs: float = Field(1.0, gt=0)
    per_device_train_batch_size: int = Field(2, gt=0)
    per_device_eval_batch_size: int = Field(2, gt=0)
    gradient_accumulation_steps: int = Field(8, gt=0)
    learning_rate: float = Field(5e-6, gt=0)
    warmup_ratio: float = Field(0.1, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_reference(self):
        if self.lora.bias != "none":
            raise ValueError("DPO requires lora.bias=none to keep the shared reference frozen")
        return self


def _merge_overrides(base: dict, overrides: dict) -> dict:
    merged = base.copy()
    for key, value in overrides.items():
        # Also accept dotted overrides such as lora.r.
        root, dot, rest = key.partition(".")
        if dot:
            value = {rest: value}
        if isinstance(value, dict) and isinstance(merged.get(root), dict):
            value = _merge_overrides(merged[root], value)
        merged[root] = value
    return merged


class SweepMatrixConfig(Settings):
    matrix_name: str = Field(min_length=1)
    base_config: SFTExperimentConfig
    runs: list[dict[str, Any]] = Field(min_length=1)

    def expand_runs(self) -> list[SFTExperimentConfig]:
        base = self.base_config.model_dump()
        expanded = [
            SFTExperimentConfig.model_validate(_merge_overrides(base, overrides))
            for overrides in self.runs
        ]
        if len({run.run_name for run in expanded}) != len(expanded):
            raise ValueError("Sweep run names must be unique")
        return expanded

    @model_validator(mode="after")
    def validate_runs(self):
        self.expand_runs()
        return self


ConfigType = TypeVar("ConfigType", bound=Settings)


def load_yaml_config(path: str | Path, config_class: type[ConfigType]) -> ConfigType:
    with Path(path).open(encoding="utf-8") as handle:
        return config_class.model_validate(yaml.safe_load(handle))


@dataclass(frozen=True)
class RuntimeEnv:
    device: Literal["cuda", "mps", "cpu"]
    dtype: torch.dtype
    bf16: bool
    fp16: bool
    quantization_config: BitsAndBytesConfig | None
    report_to: list[str] | Literal["none"]


def resolve_runtime_env(config: ExperimentConfig) -> RuntimeEnv:
    if config.device == "cpu":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    fp16 = device == "cuda" and not bf16
    dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
    wandb_mode = os.environ.get("WANDB_MODE", "").strip().lower()
    wandb_enabled = wandb_mode == "offline" or bool(os.environ.get("WANDB_API_KEY", "").strip())
    report_to = ["wandb"] if config.use_wandb and wandb_enabled else "none"
    quantization = None
    settings = config.quantization
    merge_sft = isinstance(config, DPOExperimentConfig) and config.reference_strategy == "merge_sft"
    if settings.use_4bit and merge_sft:
        warnings.warn(
            "merge_sft requires an unquantized base. 4-bit loading is disabled.", stacklevel=2
        )
    elif settings.use_4bit:
        if device != "cuda" or sys.platform != "linux" or find_spec("bitsandbytes") is None:
            warnings.warn(
                "4-bit training requires Linux CUDA and bitsandbytes. Using unquantized LoRA.",
                stacklevel=2,
            )
        else:
            compute_dtype = getattr(torch, settings.bnb_4bit_compute_dtype)
            if compute_dtype == torch.bfloat16 and not bf16:
                compute_dtype = torch.float16
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=settings.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=settings.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
    return RuntimeEnv(device, dtype, bf16, fp16, quantization, report_to)
