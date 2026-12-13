"""Compose feedback adapters, generate completions, and export standalone weights."""

import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from projects.feedback_finetune.data.models import Message

from .config import pretrained_dtype_kwargs

ADAPTER_LINEAGE_FILE = "feedback_adapter.json"


def load_tokenizer(model_path: str | Path, adapter_path: Path | None = None):
    source = (
        adapter_path
        if adapter_path is not None and (adapter_path / "tokenizer_config.json").is_file()
        else model_path
    )
    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _sft_parent(
    adapter_path: Path, sft_adapter_path: str | Path | None, base_is_merged_sft: bool
) -> Path | None:
    if not (adapter_path / "adapter_config.json").is_file():
        raise ValueError(f"Adapter checkpoint not found: {adapter_path}")
    if sft_adapter_path is not None and base_is_merged_sft:
        raise ValueError("Specify either the SFT parent adapter or an already merged SFT base")
    parent = Path(sft_adapter_path) if sft_adapter_path is not None else None
    lineage_path = adapter_path / ADAPTER_LINEAGE_FILE
    if lineage_path.is_file():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage["reference_strategy"] == "peft_ref_adapter":
            if parent is not None or base_is_merged_sft:
                raise ValueError("A peft_ref_adapter policy requires the original base model")
        elif parent is None and not base_is_merged_sft:
            parent = adapter_path / lineage["sft_adapter"]
    if parent is not None and not (parent / "adapter_config.json").is_file():
        raise ValueError("SFT parent adapter is missing. Pass sft_adapter_path explicitly.")
    return parent


def _load_feedback_model(
    base_model_path: str | Path,
    adapter_path: Path | None,
    torch_dtype: str,
    sft_parent: Path | None,
):
    # A DPO adapter trained on merged SFT weights must be attached after reconstructing them.
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path, **pretrained_dtype_kwargs(torch_dtype)
    )
    if sft_parent is not None:
        model = PeftModel.from_pretrained(model, sft_parent).merge_and_unload(safe_merge=True)
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path)
    return model


def merge_lora_to_directory(
    base_model_path: str | Path,
    adapter_path: str | Path,
    output_dir: Path,
    torch_dtype: str = "auto",
    *,
    sft_adapter_path: str | Path | None = None,
    base_is_merged_sft: bool = False,
) -> Path:
    adapter_path = Path(adapter_path)
    output_dir = Path(output_dir)
    parent = _sft_parent(adapter_path, sft_adapter_path, base_is_merged_sft)
    source_dirs = (adapter_path, Path(base_model_path), parent)
    if any(
        source is not None and source.resolve() == output_dir.resolve() for source in source_dirs
    ):
        raise ValueError("Export to a new directory to preserve the model and adapter inputs")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("The export directory must be empty")
    model = _load_feedback_model(base_model_path, adapter_path, torch_dtype, parent)
    tokenizer = load_tokenizer(base_model_path, adapter_path)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        checkpoint = Path(temporary) / "checkpoint"
        model.merge_and_unload(safe_merge=True).save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        checkpoint.replace(output_dir)
    return output_dir


Chat = Sequence[dict[str, str] | Message]


class FeedbackGenerator:
    """Generate assistant text from a single chat or a batch of chats."""

    def __init__(
        self,
        base_model_path: str | Path,
        adapter_path: str | Path | None = None,
        *,
        sft_adapter_path: str | Path | None = None,
        base_is_merged_sft: bool = False,
        device: str | torch.device | None = None,
        torch_dtype: str = "auto",
    ):
        adapter = Path(adapter_path) if adapter_path is not None else None
        parent = (
            _sft_parent(adapter, sft_adapter_path, base_is_merged_sft)
            if adapter is not None
            else None
        )
        self.tokenizer = load_tokenizer(base_model_path, adapter)
        self.tokenizer.padding_side = "left"
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        self.model = (
            _load_feedback_model(base_model_path, adapter, torch_dtype, parent).to(device).eval()
        )

    @torch.inference_mode()
    def generate(
        self, messages: Chat | Sequence[Chat], *, max_new_tokens: int = 256
    ) -> str | list[str]:
        if not messages:
            raise ValueError("Provide at least one chat containing a user message")
        single = isinstance(messages[0], (dict, Message))
        chats = [messages] if single else messages
        if any(not chat for chat in chats):
            raise ValueError("Chats cannot be empty")
        conversations = [
            [message.model_dump() if isinstance(message, Message) else message for message in chat]
            for chat in chats
        ]
        inputs = self.tokenizer.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        sequences = self.model.generate(
            **inputs,
            pad_token_id=self.tokenizer.pad_token_id,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        decoded = self.tokenizer.batch_decode(
            sequences[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        results = [text.strip() for text in decoded]
        return results[0] if single else results
