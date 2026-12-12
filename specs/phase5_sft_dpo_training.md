# Phase 5 Engineering Specification: PEFT + TRL Two-Stage Training (LoRA/QLoRA SFT -> DPO), Hyperparameter Matrix & Local Dry-Run Verification

## 1. Objective
Implement the complete, production-grade **Post-Training & Model Export Engine** for **Project 2 (`projects/feedback_finetune`)** using native **PyTorch + Hugging Face Transformers + PEFT + TRL + W&B**:
1. **Stage 1 — Supervised Fine-Tuning (`sft_runner.py`)**:
   - Base model target: `Qwen/Qwen2.5-7B-Instruct` (configurable to any Qwen2 causal LM, including a tiny local offline `Qwen2ForCausalLM` fixture for zero-download CPU/MPS dry-run smoke tests).
   - **Completion-Only Loss Masking**: Prompt tokens (`system` + `user`) are masked out (`-100` in labels / TRL `prompt`+`completion` format with `completion_only_loss=True`) so cross-entropy loss optimizes **strictly** the 5-slot assistant pedagogical feedback!
   - Supports **LoRA** (BF16/FP16/FP32) and **4-bit NF4 QLoRA** (`BitsAndBytesConfig` with double quantization on Linux CUDA GPUs, degrading cleanly when not on CUDA).
   - Computes and records `train_loss`, `eval_loss`, **`eval_perplexity`** (`exp(eval_loss)`), trainable parameter ratio, and W&B tracking metadata.
2. **Hyperparameter Ablation Matrix (`configs/sft_sweep_matrix.yaml`)**:
   - Declarative YAML experiment matrix comparing **`learning_rate`**, **`lora_r` & `lora_alpha`**, and **`num_train_epochs`**, with explicit engineering rationale documented for every hyperparameter choice.
3. **Stage 2 — Direct Preference Optimization (`dpo_runner.py`)**:
   - Initializes policy from the **Stage-1 SFT model** and constrains policy drift strictly relative to **$\pi_{\text{SFT}}$** (NOT reverting $\pi_{\text{ref}}$ to raw untuned base!).
   - Supports two memory-efficient PEFT reference strategies:
     1. `"merge_sft"` (merges Stage-1 SFT LoRA into base model in BF16/FP32, attaches a fresh Stage-2 DPO `LoraConfig`, passes `ref_model=None` so disabling the DPO adapter yields exact $\pi_{\text{SFT}}$ with 1x model memory!).
     2. `"peft_ref_adapter"` (for 4-bit QLoRA where weights cannot be losslessly merged in 4-bit: loads Stage-1 SFT adapter twice—trainable `"default"` policy adapter and frozen `"ref"` reference adapter with `DPOConfig(model_adapter_name="default", ref_adapter_name="ref")`!).
4. **Inference & Adapter Merge Export (`inference.py`)**:
   - Supports batch/single inference across Base, SFT-LoRA, and DPO-LoRA checkpoints + clean `merge_and_unload()` full-model export for downstream `vLLM` deployment in Phase 7.

---

## 2. Verified Installed Package Signatures (CRITICAL — Match Exactly!)
Installed in `.venv`: `torch==2.15.0`, `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`, `accelerate==1.16.0`, `wandb==0.31.3`.
- **`trl.SFTTrainer.__init__`**: accepts `(model, args: SFTConfig, data_collator=None, train_dataset=None, eval_dataset=None, processing_class=tokenizer, peft_config=None, quantization_config=None, ...)`. **Note**: Use `processing_class=tokenizer` (NOT `tokenizer=tokenizer`!).
- **`trl.SFTConfig`**: uses `max_length` (NOT `max_seq_length`), `eval_strategy` (NOT `evaluation_strategy`), `completion_only_loss=True` (works natively with prompt-completion datasets `{"prompt": list[dict], "completion": list[dict]}`, whereas `assistant_only_loss=True` on `"messages"` requires `{% generation %}` tags absent from Qwen2.5's chat template—so convert `SFTRecord.messages` to `{"prompt": messages[:-1], "completion": [messages[-1]]}` with `completion_only_loss=True`!).
- **`trl.DPOTrainer.__init__`**: accepts `(model, ref_model=None, args: DPOConfig = None, train_dataset=None, eval_dataset=None, processing_class=tokenizer, peft_config=None, ...)`.
- **`trl.DPOConfig`**: uses `beta=0.1`, `loss_type="sigmoid"`, `max_length=2048`, `eval_strategy`, `report_to`, and supports `model_adapter_name` / `ref_adapter_name` if present on `DPOConfig` (verify attribute existence dynamically or support explicit `ref_model` fallback in tiny tests).

---

## 3. Files & Modules to Implement

```text
projects/
└── feedback_finetune/
    ├── README.md                              # Updated with Phase 5 training architecture, hyperparam rationale & CLI usage
    ├── configs/
    │   ├── sft_qwen25_7b_qlora.yaml           # Production Stage-1 SFT config (Qwen/Qwen2.5-7B-Instruct, r=16, alpha=32, lr=2e-4, max_length=2048)
    │   ├── sft_sweep_matrix.yaml              # 6-experiment ablation matrix (lr x rank/alpha x epochs) + trade-off notes
    │   └── dpo_qwen25_7b_lora.yaml            # Production Stage-2 DPO config (beta=0.1, lr=5e-6, epochs=1, merge_sft / peft_ref_adapter)
    └── training/
        ├── __init__.py
        ├── config.py                          # Pydantic configs: LoRASettings, QuantizationSettings, SFTExperimentConfig, DPOExperimentConfig, SweepMatrixConfig + YAML loader + device/precision resolver
        ├── tokenization.py                    # ChatML dataset converters (SFT prompt/completion + explicit label-mask inspector, DPO conversational dataset) + tiny Qwen2 offline fixture builder
        ├── sft_runner.py                      # run_sft_experiment() + sweep runner + trainable param summary + eval perplexity + metrics JSON export
        ├── dpo_runner.py                      # run_dpo_experiment() supporting merge_sft and peft_ref_adapter two-stage alignment + reward metrics JSON export
        └── inference.py                       # FeedbackGenerator (Base / LoRA / Merged) + merge_lora_to_directory() for vLLM serving
scripts/
├── run_sft_train.py                           # CLI for Stage-1 SFT (--config, --sweep, --run-name, --tiny-smoke)
├── run_dpo_train.py                           # CLI for Stage-2 DPO (--config, --sft-adapter, --tiny-smoke)
└── export_merged_model.py                     # CLI to merge LoRA adapter into base weights for vLLM
tests/
└── test_phase5_training.py                    # Real PyTorch/PEFT/TRL end-to-end tests on tiny Qwen2 (SFT -> Merge -> DPO -> Inference)
```

---

## 4. Detailed Component Contracts

### 4.1 Configuration & Sweep Matrix (`projects/feedback_finetune/training/config.py` & `configs/*.yaml`)
- **`LoRASettings(BaseModel)`**:
  - `r: int = 16`, `lora_alpha: int = 32`, `lora_dropout: float = 0.05`, `bias: Literal["none", "all", "lora_only"] = "none"`, `target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`.
- **`QuantizationSettings(BaseModel)`**:
  - `use_4bit: bool = True`, `bnb_4bit_quant_type: str = "nf4"`, `bnb_4bit_use_double_quant: bool = True`, `bnb_4bit_compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"`.
- **`SFTExperimentConfig(BaseModel)`**:
  - `run_name: str`, `base_model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct"`, `max_length: int = 2048`, `num_train_epochs: float = 2.0`, `max_steps: int = -1`, `per_device_train_batch_size: int = 4`, `per_device_eval_batch_size: int = 4`, `gradient_accumulation_steps: int = 4`, `learning_rate: float = 2e-4`, `lr_scheduler_type: str = "cosine"`, `warmup_ratio: float = 0.05`, `weight_decay: float = 0.01`, `logging_steps: int = 10`, `eval_steps: int = 50`, `save_steps: int = 100`, `gradient_checkpointing: bool = True`, `completion_only_loss: bool = True`, `seed: int = 42`, `wandb_project: str = "alix-feedback-finetune"`, `use_wandb: bool = True`, `lora: LoRASettings`, `quantization: QuantizationSettings`, `rationale: str = ""`.
- **`SweepMatrixConfig(BaseModel)`**:
  - `matrix_name: str`, `base_config: SFTExperimentConfig`, `runs: list[dict[str, Any]]` (each entry overrides specific fields like `run_name`, `learning_rate`, `lora.r`, `lora.lora_alpha`, `num_train_epochs`, `rationale`), with `expand_runs() -> list[SFTExperimentConfig]` producing **6 concrete ablation configs**:
    1. `sft_baseline_r16_lr2e4_ep2` (Recommended anchor: `r=16, alpha=32, lr=2e-4, epochs=2`)
    2. `sft_low_lr_5e5` (`lr=5e-5` — tests underfitting / slow format convergence)
    3. `sft_high_lr_5e4` (`lr=5e-4` — tests gradient instability / forgetting risk)
    4. `sft_low_rank_r8` (`r=8, alpha=16` — tests parameter efficiency lower bound)
    5. `sft_high_rank_r32` (`r=32, alpha=64` — tests capacity gain vs validation overfitting)
    6. `sft_epochs_3` (`epochs=3` — tests 3rd-epoch validation loss plateau / overfitting check)
- **`DPOExperimentConfig(BaseModel)`**:
  - `run_name: str = "dpo_qwen25_7b_beta01_lr5e6"`, `base_model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct"`, `sft_adapter_path: str | None = None`, `reference_strategy: Literal["merge_sft", "peft_ref_adapter"] = "merge_sft"`, `beta: float = 0.1`, `loss_type: str = "sigmoid"`, `max_length: int = 2048`, `num_train_epochs: float = 1.0`, `max_steps: int = -1`, `per_device_train_batch_size: int = 2`, `per_device_eval_batch_size: int = 2`, `gradient_accumulation_steps: int = 8`, `learning_rate: float = 5e-6`, `lr_scheduler_type: str = "cosine"`, `warmup_ratio: float = 0.1`, `gradient_checkpointing: bool = True`, `seed: int = 42`, `wandb_project: str = "alix-feedback-finetune"`, `use_wandb: bool = True`, `lora: LoRASettings`, `quantization: QuantizationSettings`.
- **Precision & W&B Auto-Resolution (`resolve_runtime_env`)**:
  - Automatically detects `cuda` (uses `bf16=True` when `torch.cuda.is_bf16_supported()` else `fp16=True`), `mps` / `cpu` (uses `fp32` i.e. `bf16=False, fp16=False`, and disables 4-bit `BitsAndBytesConfig` cleanly with a warning when CUDA/bitsandbytes is unavailable!).
  - Sets `report_to=["wandb"]` ONLY when `config.use_wandb` is `True` AND `WANDB_API_KEY` is non-empty in environment; otherwise `report_to="none"` so offline/CI runs never hang waiting for interactive `wandb login`!

### 4.2 Tokenization, Loss Masking Inspector & Tiny Qwen2 Fixture (`tokenization.py`)
- **`load_sft_hf_dataset(jsonl_path: Path) -> datasets.Dataset`**:
  - Reads `SFTRecord` JSONL and maps each row to `{"prompt": [m.model_dump() for m in row.messages[:-1]], "completion": [row.messages[-1].model_dump()], "task_type": row.task_type.value, "cefr_level": row.cefr_level.value}`.
- **`inspect_completion_loss_mask(tokenizer, record: SFTRecord, max_length: int = 2048) -> dict`**:
  - Tokenizes `prompt` prefix (`apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)`) and full `messages` (`apply_chat_template(messages, tokenize=True)`), constructs `input_ids` and `labels` where `labels[:prompt_len] = -100`, and returns `{"total_tokens": ..., "masked_prompt_tokens": ..., "supervised_completion_tokens": ..., "prompt_masked_ratio": ...}` — both for explicit unit-test verification of loss masking and interview diagnostics!
- **`load_dpo_hf_dataset(jsonl_path: Path) -> datasets.Dataset`**:
  - Reads `DPORecord` JSONL into `{"prompt": ..., "chosen": ..., "rejected": ...}` conversational columns expected by `trl.DPOTrainer`.
- **`create_tiny_qwen2_checkpoint(target_dir: Path) -> Path`**:
  - Creates a deterministic offline tiny `Qwen2ForCausalLM` (`Qwen2Config(vocab_size=1024, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048, eos_token_id=2, pad_token_id=0, bos_token_id=1)`) and a self-contained `PreTrainedTokenizerFast` (`tokenizers.Tokenizer` WordLevel/BPE trained on basic ASCII+CJK characters + special tokens `<|pad|>`, `<|bos|>`, `<|im_end|>`, `<|im_start|>` with a clean Qwen2 ChatML `chat_template`) saved to `target_dir`. Zero network downloads!

### 4.3 Stage-1 SFT Runner (`sft_runner.py`) & Stage-2 DPO Runner (`dpo_runner.py`)
- **`run_sft_experiment(config: SFTExperimentConfig, train_jsonl: Path, val_jsonl: Path, output_dir: Path) -> dict`**:
  - Loads tokenizer & base model (applying 4-bit NF4 `BitsAndBytesConfig` + `prepare_model_for_kbit_training` when on CUDA and `use_4bit=True`).
  - Attaches `LoraConfig` via `SFTTrainer(..., peft_config=lora_config, processing_class=tokenizer)` (or `get_peft_model`), counts `(trainable_params, total_params, trainable_pct)`, trains, runs `.evaluate()`, computes `eval_loss` and `eval_perplexity = math.exp(min(eval_loss, 20.0))`, saves adapter + tokenizer to `output_dir / "adapter"`, and writes `output_dir / "sft_metrics.json"`.
- **`run_dpo_experiment(config: DPOExperimentConfig, train_jsonl: Path, val_jsonl: Path, output_dir: Path) -> dict`**:
  - Requires `config.sft_adapter_path` (validates path exists!).
  - Implements **both** two-stage reference strategies cleanly:
    - `"merge_sft"`: Loads base model -> wraps with `PeftModel.from_pretrained(base, sft_adapter_path)` -> calls `merged_sft = peft_model.merge_and_unload()` -> passes `model=merged_sft, ref_model=None, peft_config=dpo_lora_config` into `DPOTrainer`! (Verify in tests that before DPO step 1, active policy == frozen SFT reference, and after DPO training, DPO adapter weights update while SFT base weights remain intact!)
    - `"peft_ref_adapter"`: Loads base model -> loads Stage-1 SFT adapter as `"default"` (`is_trainable=True`) AND loads the same Stage-1 SFT adapter a second time as `"ref"` (`is_trainable=False`), configuring `DPOConfig(..., model_adapter_name="default", ref_adapter_name="ref", force_use_ref_model=False)` (or passing explicit frozen `ref_model` fallback if needed).
  - Trains with `trl.DPOTrainer`, runs `.evaluate()`, saves Stage-2 DPO adapter to `output_dir / "adapter"`, and writes `output_dir / "dpo_metrics.json"` (including `train_loss`, `eval_loss`, and logged reward margins/accuracies).

### 4.4 Inference & Merge Export (`inference.py`)
- `merge_lora_to_directory(base_model_path: str | Path, adapter_path: str | Path, output_dir: Path, torch_dtype: str = "auto") -> Path`:
  - Loads base model + `PeftModel`, merges via `merge_and_unload()`, saves standalone HuggingFace checkpoint + tokenizer to `output_dir` (so `vLLM` can serve the merged model or quantize to INT8 directly in Phase 7!).
- `FeedbackGenerator`:
  - Loads Base, Base+SFT-Adapter, Base+Merged-SFT+DPO-Adapter, or standalone Merged model, applies `apply_chat_template(..., add_generation_prompt=True)`, and generates feedback cleanly.

### 4.5 CLI Scripts & Unit Tests (`tests/test_phase5_training.py`)
- `scripts/run_sft_train.py`: supports `--config`, `--sweep` (expands `sft_sweep_matrix.yaml`, supports `--dry-run-plan` printing the 6-run matrix table without training, or `--only-run <name>`), and `--tiny-smoke` (builds tiny Qwen2 + 16 sample rows from Phase 4 offline builder in a temp/storage folder and executes real 2-step SFT + eval!).
- `scripts/run_dpo_train.py`: supports `--config`, `--sft-adapter`, and `--tiny-smoke` (executes real Stage-1 SFT -> Stage-2 DPO on tiny Qwen2!).
- `scripts/export_merged_model.py`: merges adapter into standalone checkpoint.
- `tests/test_phase5_training.py`:
  1. YAML loading & validation of all 3 production configs (`sft_qwen25_7b_qlora.yaml`, `sft_sweep_matrix.yaml` expanding to 6 distinct runs with rationales, `dpo_qwen25_7b_lora.yaml`).
  2. Precision & W&B guard tests: missing `WANDB_API_KEY` forces `report_to == "none"`; non-CUDA runtime disables 4-bit `BitsAndBytesConfig` gracefully without crashing.
  3. Tokenization & Completion-Only Loss Masking test: verifies prompt tokens (`system` + `user`) are masked to `-100` while assistant 5-slot tokens have valid positive token IDs.
  4. **Real End-to-End Two-Stage Training Smoke Test on Tiny Qwen2** (`CPU`, `< 15s`):
     - Runs 2 steps of `run_sft_experiment` -> asserts `adapter_config.json` & `adapter_model.safetensors` exist, `0 < trainable_pct < 25`, finite `eval_loss` & `eval_perplexity`.
     - Runs 2 steps of `run_dpo_experiment` initialized from that SFT adapter (`reference_strategy="merge_sft"` AND `"peft_ref_adapter"`) -> asserts DPO adapter & `dpo_metrics.json` saved cleanly!
     - Runs `merge_lora_to_directory` + `FeedbackGenerator.generate(...)` -> asserts non-empty decoded text output!
  5. Subprocess CLI test (`run_sft_train.py --sweep --dry-run-plan` and `--tiny-smoke`) isolated from root `.env`.

---

## 5. Acceptance Criteria
- `.venv/bin/pytest` passes 100% across all Phases 0–5.
- `.venv/bin/ruff check .` passes with 0 errors.
- `.venv/bin/python scripts/run_sft_train.py --tiny-smoke` and `.venv/bin/python scripts/run_dpo_train.py --tiny-smoke` both succeed offline in `< 20s`.
- Zero personal machine paths (`/Volumes/...` or `/Users/...`) in any repository file.
