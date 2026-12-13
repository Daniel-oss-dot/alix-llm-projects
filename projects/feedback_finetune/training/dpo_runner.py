"""Train preference adapters against a fixed copy of the SFT policy."""

import os
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import set_seed
from trl import DPOConfig, DPOTrainer

from .config import DPOExperimentConfig, resolve_runtime_env
from .inference import ADAPTER_LINEAGE_FILE, load_tokenizer
from .sft_runner import (
    _check_prepared_splits,
    _load_training_base,
    _run_metadata,
    _trainer_options,
    _trainer_tokenizer_kwargs,
    _wandb_scope,
    _write_json,
)
from .tokenization import load_dpo_hf_dataset


def _match_reference_dtype(model: PeftModel) -> None:
    """Keep both adapter forwards at identical precision, including on BF16 QLoRA."""
    model.set_adapter("default")
    for name, parameter in model.named_parameters():
        if ".ref." in name:
            policy = model.get_parameter(name.replace(".ref.", ".default."))
            parameter.data = parameter.data.to(dtype=policy.dtype)
            parameter.requires_grad_(False)


def run_dpo_experiment(
    config: DPOExperimentConfig, train_jsonl: Path, val_jsonl: Path, output_dir: Path
) -> dict:
    if not config.sft_adapter_path:
        raise ValueError("DPO requires sft_adapter_path from a completed SFT run")
    sft_adapter = Path(config.sft_adapter_path)
    if not (sft_adapter / "adapter_config.json").is_file():
        raise ValueError(f"SFT adapter checkpoint not found: {sft_adapter}")
    output_dir = Path(output_dir)
    adapter_dir = output_dir / "adapter"
    if adapter_dir.resolve() == sft_adapter.resolve():
        raise ValueError("DPO output must differ from its input SFT adapter")

    merge_sft = config.reference_strategy == "merge_sft"
    sft_peft = PeftConfig.from_pretrained(sft_adapter)
    if not merge_sft and getattr(sft_peft, "bias", "none") != "none":
        raise ValueError("peft_ref_adapter requires an SFT adapter with bias=none")

    train_dataset = load_dpo_hf_dataset(train_jsonl)
    eval_dataset = load_dpo_hf_dataset(val_jsonl)
    runtime = resolve_runtime_env(config)
    set_seed(config.seed)
    tokenizer = load_tokenizer(config.base_model_name_or_path, sft_adapter)
    merge_dtype = torch.bfloat16 if runtime.bf16 else torch.float32
    base = _load_training_base(config, runtime, dtype=merge_dtype if merge_sft else None)
    model = PeftModel.from_pretrained(
        base, sft_adapter, adapter_name="default", is_trainable=not merge_sft
    )

    fields = DPOConfig.__dataclass_fields__
    eval_strategy = "eval_strategy" if "eval_strategy" in fields else "evaluation_strategy"
    adapter_options = {}
    dpo_lora = None
    if merge_sft:
        model = model.merge_and_unload(safe_merge=True)
        dpo_lora = config.lora.to_peft_config()
    elif {"model_adapter_name", "ref_adapter_name"} <= fields.keys():
        model.load_adapter(sft_adapter, adapter_name="ref", is_trainable=False)
        adapter_options.update(model_adapter_name="default", ref_adapter_name="ref")
        if "force_use_ref_model" in fields:
            adapter_options["force_use_ref_model"] = False
    # TRL 1.20 creates a frozen "ref" copy of "default" for an existing PEFT model.
    args = DPOConfig(
        **_trainer_options(config, runtime, output_dir, config_cls=DPOConfig),
        **adapter_options,
        **{eval_strategy: "no"},
        beta=config.beta,
        loss_type=config.loss_type,
        save_strategy="no",
        logging_steps=10,
        logging_first_step=True,
    )
    with _wandb_scope(config, runtime):
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            **_trainer_tokenizer_kwargs(DPOTrainer, tokenizer),
            peft_config=dpo_lora,
        )
        _check_prepared_splits(trainer)
        if not merge_sft:
            if "ref" not in trainer.model.peft_config:
                raise RuntimeError("TRL did not initialize the frozen SFT reference adapter")
            _match_reference_dtype(trainer.model)
        metrics = _run_metadata(config, runtime, trainer)
        metrics["reference_strategy"] = config.reference_strategy
        train = trainer.train()
        evaluation = trainer.evaluate()
        metrics.update(train.metrics)
        metrics.update(evaluation)
        for entry in trainer.state.log_history:
            metrics.update(
                {f"train_{key}": value for key, value in entry.items() if "rewards/" in key}
            )

        # Gather the model state on all ranks if sharded, then export only the policy.
        accelerator = trainer.accelerator
        accelerator.unwrap_model(trainer.model).save_pretrained(
            adapter_dir,
            state_dict=accelerator.get_state_dict(trainer.model_wrapped),
            selected_adapters=["default"],
            is_main_process=trainer.is_world_process_zero(),
        )
        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(adapter_dir)
            _write_json(
                adapter_dir / ADAPTER_LINEAGE_FILE,
                {
                    "reference_strategy": config.reference_strategy,
                    "sft_adapter": os.path.relpath(sft_adapter.resolve(), adapter_dir.resolve()),
                },
            )
            _write_json(output_dir / "dpo_metrics.json", metrics)
        trainer.accelerator.wait_for_everyone()
    return metrics
