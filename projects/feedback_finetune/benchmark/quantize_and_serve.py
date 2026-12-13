"""Build vLLM launch commands and calibrate a compressed W8A8 checkpoint."""

import gc
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from projects.feedback_finetune.data.models import SFTRecord

Quantization = Literal["compressed-tensors", "bitsandbytes", "fp8"]


def build_vllm_serve_command(
    model: str | Path,
    *,
    precision: Literal["bf16", "fp16", "int8"] = "bf16",
    quantization: Quantization | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: str = "alix-feedback",
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.90,
    enable_prefix_caching: bool = True,
    fp8_kv_cache: bool = False,
) -> list[str]:
    """Use a calibrated checkpoint for compressed-tensors or a prequantized BnB INT8 model."""
    dtypes = {"bf16": "bfloat16", "fp16": "float16", "int8": "auto"}
    if precision not in dtypes:
        raise ValueError(f"Unsupported precision: {precision}")
    if quantization not in (None, "compressed-tensors", "bitsandbytes", "fp8"):
        raise ValueError(f"Unsupported quantization: {quantization}")
    if precision == "int8":
        quantization = quantization or "compressed-tensors"
        if quantization == "fp8":
            raise ValueError("FP8 uses a separate weight format from INT8")
    if not 0 < gpu_memory_utilization <= 1 or max_model_len < 1 or not 0 < port < 65536:
        raise ValueError("Invalid vLLM memory utilization, model length, or port")
    command = [
        "vllm",
        "serve",
        str(model),
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        served_model_name,
        "--dtype",
        dtypes[precision],
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--generation-config",
        "vllm",
    ]
    if enable_prefix_caching:
        command.append("--enable-prefix-caching")
    else:
        command.append("--no-enable-prefix-caching")
    if quantization:
        command.extend(["--quantization", quantization])
    if quantization == "bitsandbytes":
        command.extend(["--load-format", "bitsandbytes"])
    if fp8_kv_cache:
        command.extend(["--kv-cache-dtype", "fp8"])
    return command


def export_w8a8_int8_for_vllm(
    model: str | Path,
    calibration_records: list[SFTRecord],
    output_dir: Path,
    *,
    num_calibration_samples: int = 512,
    max_seq_length: int = 2048,
    seed: int = 42,
    torch_dtype: str = "auto",
) -> Path:
    """Calibrate SmoothQuant + GPTQ using training chats and save compressed tensors."""
    if not calibration_records or num_calibration_samples < 1 or max_seq_length < 1:
        raise ValueError("Calibration requires training records and positive sample/length limits")
    output_dir = Path(output_dir)
    if output_dir.resolve() == Path(model).resolve():
        raise ValueError("Export to a new directory to preserve the model")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("The INT8 export directory must be empty")

    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from projects.feedback_finetune.training.config import pretrained_dtype_kwargs

    try:
        from llmcompressor.modifiers.quantization import GPTQModifier
    except ImportError:
        from llmcompressor.modifiers.gptq import GPTQModifier
    try:
        from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
    except ImportError:
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier

    tokenizer = AutoTokenizer.from_pretrained(model)
    dataset = Dataset.from_list(
        [
            {"messages": [message.model_dump() for message in record.messages]}
            for record in calibration_records
        ]
    ).shuffle(seed=seed)
    sample_count = min(num_calibration_samples, len(dataset))
    dataset = dataset.select(range(sample_count))

    def tokenize(example):
        chat = tokenizer.apply_chat_template(example["messages"], tokenize=False)
        return tokenizer(chat, add_special_tokens=False, truncation=True, max_length=max_seq_length)

    dataset = dataset.map(tokenize, remove_columns=dataset.column_names)
    weights = AutoModelForCausalLM.from_pretrained(model, **pretrained_dtype_kwargs(torch_dtype))
    oneshot(
        model=weights,
        processor=tokenizer,
        dataset=dataset,
        recipe=[
            SmoothQuantModifier(smoothing_strength=0.8),
            GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
        ],
        max_seq_length=max_seq_length,
        num_calibration_samples=sample_count,
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as directory:
        checkpoint = Path(directory) / "checkpoint"
        weights.save_pretrained(checkpoint, save_compressed=True)
        tokenizer.save_pretrained(checkpoint)
        checkpoint.replace(output_dir)
    del weights
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return output_dir
