"""Phase 4 JSONL to conversational TRL datasets and local Qwen2 fixtures."""

from itertools import takewhile
from pathlib import Path

import torch
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from projects.feedback_finetune.data import DPORecord, SFTRecord, build_feedback_dataset

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def _read_records(jsonl_path: Path, record_class: type[SFTRecord] | type[DPORecord]):
    with Path(jsonl_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield record_class.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid {record_class.__name__} at {jsonl_path}:{line_number}"
                ) from exc


def _sft_row(record: SFTRecord) -> dict:
    if len(record.messages) < 2 or record.messages[-1].role != "assistant":
        raise ValueError(
            f"SFT record {record.sample_id} requires a prompt and final assistant reply"
        )
    return {
        "prompt": [message.model_dump() for message in record.messages[:-1]],
        "completion": [record.messages[-1].model_dump()],
        "task_type": record.task_type.value,
        "cefr_level": record.cefr_level.value,
    }


def load_sft_hf_dataset(jsonl_path: Path) -> Dataset:
    rows = [_sft_row(record) for record in _read_records(jsonl_path, SFTRecord)]
    if not rows:
        raise ValueError(f"SFT dataset is empty: {jsonl_path}")
    return Dataset.from_list(rows)


def load_dpo_hf_dataset(jsonl_path: Path) -> Dataset:
    rows = [
        record.model_dump(include={"prompt", "chosen", "rejected"})
        for record in _read_records(jsonl_path, DPORecord)
    ]
    if not rows:
        raise ValueError(f"DPO dataset is empty: {jsonl_path}")
    return Dataset.from_list(rows)


def inspect_completion_loss_mask(tokenizer, record: SFTRecord, max_length: int = 2048) -> dict:
    """Inspect the same prompt boundary and keep-start truncation used by SFTTrainer."""
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    row = _sft_row(record)
    prompt_ids = tokenizer.apply_chat_template(
        row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=True
    )["input_ids"]
    full_ids = tokenizer.apply_chat_template(
        row["prompt"] + row["completion"], tokenize=True, return_dict=True
    )["input_ids"]
    # BPE can merge tokens at the assistant header boundary. TRL uses the common prefix.
    prompt_len = sum(
        1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(prompt_ids, full_ids))
    )
    input_ids = full_ids[:max_length]
    masked = min(prompt_len, len(input_ids))
    labels = [-100] * masked + input_ids[masked:]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "total_tokens": len(input_ids),
        "masked_prompt_tokens": masked,
        "supervised_completion_tokens": len(labels) - masked,
        "prompt_masked_ratio": masked / len(input_ids),
    }


def create_tiny_qwen2_checkpoint(target_dir: Path) -> Path:
    target_dir = Path(target_dir)
    special_tokens = ["<|pad|>", "<|bos|>", "<|im_end|>", "<|im_start|>", "<|endoftext|>"]
    backend = Tokenizer(models.BPE(unk_token=special_tokens[4]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [
            "system user assistant Feedback Correction Explanation Example Practice",
            "Give five bilingual feedback sections. I go to school every day. We practiced yesterday.",
            "英语学习反馈：等级、亮点、纠正、解释、示例、练习。用简单的例子帮助学生理解。",
            "".join(chr(codepoint) for codepoint in range(0x4E00, 0x5400)),
        ],
        trainer=trainers.BpeTrainer(
            vocab_size=1024,
            special_tokens=special_tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=special_tokens[0],
        bos_token=special_tokens[1],
        eos_token=special_tokens[2],
        extra_special_tokens=[special_tokens[3]],
        unk_token=special_tokens[4],
        chat_template=CHATML_TEMPLATE,
        model_max_length=2048,
    )
    config = Qwen2Config(
        vocab_size=1024,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        Qwen2ForCausalLM(config).save_pretrained(target_dir)
    tokenizer.save_pretrained(target_dir)
    return target_dir


def prepare_tiny_training_inputs(directory: Path) -> tuple[Path, Path]:
    """Write 14 training and two validation rows per stage from the offline builder."""
    base = create_tiny_qwen2_checkpoint(directory / "base")
    dataset = build_feedback_dataset(source="offline", sft_total=20, dpo_total=20, eval_total=6)
    data_dir = directory / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, limit in (("sft_train", 14), ("sft_val", 2), ("dpo_train", 14), ("dpo_val", 2)):
        records = getattr(dataset, name)[:limit]
        (data_dir / f"{name}.jsonl").write_text(
            "".join(record.model_dump_json() + "\n" for record in records),
            encoding="utf-8",
        )
    return base, data_dir
