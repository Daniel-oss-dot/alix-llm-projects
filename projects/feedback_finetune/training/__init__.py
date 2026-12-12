"""Public API for Phase 5 supervised and preference training."""

from .config import (
    DPOExperimentConfig,
    LoRASettings,
    QuantizationSettings,
    SFTExperimentConfig,
    SweepMatrixConfig,
    load_yaml_config,
    resolve_runtime_env,
)
from .dpo_runner import run_dpo_experiment
from .inference import FeedbackGenerator, merge_lora_to_directory
from .sft_runner import run_sft_experiment, run_sft_sweep, trainable_parameter_summary
from .tokenization import (
    create_tiny_qwen2_checkpoint,
    inspect_completion_loss_mask,
    load_dpo_hf_dataset,
    load_sft_hf_dataset,
)

__all__ = [
    "DPOExperimentConfig",
    "FeedbackGenerator",
    "LoRASettings",
    "QuantizationSettings",
    "SFTExperimentConfig",
    "SweepMatrixConfig",
    "create_tiny_qwen2_checkpoint",
    "inspect_completion_loss_mask",
    "load_dpo_hf_dataset",
    "load_sft_hf_dataset",
    "load_yaml_config",
    "merge_lora_to_directory",
    "resolve_runtime_env",
    "run_dpo_experiment",
    "run_sft_experiment",
    "run_sft_sweep",
    "trainable_parameter_summary",
]
