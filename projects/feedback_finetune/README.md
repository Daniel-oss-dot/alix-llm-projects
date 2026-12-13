# Alix English Learning Feedback Fine-tuning

Phase 4 builds supervised fine-tuning and preference datasets for `essay_feedback`,
`spoken_correction`, and `grammar_explanation`. Each task uses five ordered bilingual
sections with a CEFR badge, a source-grounded contrast, an explanation, an example,
and an actionable exercise. Phase 5 trains these responses with Qwen2.5 LoRA/QLoRA,
optimizes feedback preferences with DPO, and exports standalone model weights.

## Build and verify

Run from the repository root with the existing virtualenv.

```sh
# Full synthetic build with no network access or .env reads
.venv/bin/python scripts/build_feedback_dataset.py --source offline --storage-dir ./storage

# Fast development run
.venv/bin/python scripts/build_feedback_dataset.py --offline --storage-dir ./storage \
  --sft-total 200 --dpo-total 60 --eval-total 30

# Public corpus build using ALIX_STORAGE_DIR and the HF_HOME cache
.venv/bin/python scripts/build_feedback_dataset.py --source hf

# Optional refinement of up to 30 selected SFT rows using configured credentials
.venv/bin/python scripts/build_feedback_dataset.py --source hf \
  --distill-limit 30 --distill-provider deepseek

.venv/bin/pytest
.venv/bin/ruff check .
```

The default seed is `4`. SFT and DPO totals use multiples of 10 to preserve the exact
9:1 split. The storage mount checks apply in both modes. Offline mode uses environment
variables and command-line arguments for settings. HF mode also reads `.env` and uses
streaming loaders with the configured `HF_HOME` cache.

## Sources and feedback construction

- [CoEdIT](https://huggingface.co/datasets/grammarly/coedit) provides learner text and
  target revisions. The adapter strips the instruction prefix before comparing the
  learner utterance with the target. Separate GEC rows support grammar inquiries.
  CoEdIT text is repurposed for spoken practice. CEFR tags are heuristic difficulty labels.
- [IELTS Writing Task 2 Evaluation](https://huggingface.co/datasets/chillies/IELTS-writing-task-2-evaluation)
  provides prompts, essays, evaluations, and band scores. The secondary
  [IELTS essay corpus](https://huggingface.co/datasets/chillies/ielts-writing-task2-essays)
  supplies scored learner essays if the primary yields too few usable rows at ingestion.
  Bands map to difficulty labels A2 below 5, B1 from 5, B2 from 6, C1 from 7, and C2 from 8.
- The authored curriculum covers 24 grammar categories across A1–C2. Offline fixtures
  use only authored text and include exact duplicates, near duplicates, out-of-budget
  inputs, and malformed completions. HF mode also mixes in authored grammar practice.

The structured builder uses token diffs to quote an exact change and explain the rule
when it can identify one. Essay revisions use quoted corrections from the evaluation
when supported by the essay, conservative grammar edits, or a clearer stance or focus
sentence. `source_mode` identifies real structured rows (`hf_structured`), accepted
refinements (`hf+llm_distilled`), offline fixtures (`offline_seed`), and authored HF
supplements (`fallback_seed`). A failed refinement preserves the structured completion.
DeepSeek uses `deepseek-chat` and DashScope uses `qwen-plus`. Refinement sends selected
learner text and drafts to the configured provider. The HF evaluation set uses only
corpus-derived rows and the build fails if it cannot fill an authentic task quota.

## Outputs and audit

Every full build writes to `settings.datasets_dir / "feedback_finetune"`.

| Artifact | Default rows | Contents |
| --- | ---: | --- |
| `sft_train.jsonl` | 4,500 | ChatML `messages` with system, task/CEFR user header, and assistant feedback |
| `sft_val.jsonl` | 500 | Same schema, with task and CEFR stratification |
| `dpo_train.jsonl` | 1,080 | TRL conversational `prompt`, `chosen`, `rejected`, and `rejection_type` |
| `dpo_val.jsonl` | 120 | Pairs derived from SFT validation prompts |
| `eval_test_100.jsonl` | 100 | `prompt`, `reference_feedback`, and `target_cefr`. Uses the same filename for scaled runs |
| `funnel_report.json` and `.md` | | Drop counts, task/CEFR and source distributions, estimated token percentiles, and leakage |

JSONL records carry `sample_id`, `task_type`, `cefr_level`, `learner_text`, and source
provenance. DPO negatives model blunt mechanical correction, academic register beyond
the learner's level, or a missing rubric section. The validator checks the headings and
body lengths, level badge, concrete contrast, Chinese and English content, and leakage
of placeholders or meta-refusals.

The cleaner uses a case-folded, punctuation- and whitespace-normalized SHA-256 key,
input and output length limits, the rubric, and word trigram Jaccard with character
trigrams for very short text. Probing the rarest shingle buckets prunes candidates
with exact recall before Jaccard verification at `0.82`. The evaluation set is reserved first with a 34/33/33 task split.
The build drops candidates at `0.65` Jaccard or higher on either the user prompt or the
learner text and audits the exported split membership before writing any artifacts.

The default offline run processed **8,349** raw candidates. It dropped **1,357** exact
duplicates, **116** length failures, **91** quality failures, **371** near duplicates,
and **298** held-out neighbors. Another **1,016** clean rows remained after quotas were
filled. The held-out audit found zero exact overlap and a maximum Jaccard of **0.6496**.
All exported SFT responses, DPO chosen responses, and evaluation references passed the
format rubric. These measurements are from authored fixtures. HF iterators and API
refinement were tested with mocks.

Git includes a [15-row SFT preview](../../data/samples/feedback_sft_preview_15.jsonl)
and a [9-row DPO preview](../../data/samples/feedback_dpo_preview_9.jsonl), both authored
and balanced by task. Regenerate them with a full `--source offline` run using
`--preview-dir data/samples`.

## Two-stage training (Phase 5)

1. **SFT.** TRL receives conversational `prompt` and `completion` columns.
   `completion_only_loss=True` masks the system and user prefix with `-100`.
   The assistant's five-slot response is supervised. The default Qwen2.5-7B
   config uses 4-bit NF4 with double quantization on Linux CUDA with bitsandbytes.
   CUDA uses BF16 when available and FP16 otherwise. MPS and CPU use FP32 LoRA.
   `sft_metrics.json` records losses, trainable parameter counts and percentage,
   and validation perplexity computed as `exp(min(eval_loss, 20))`.
2. **DPO.** Both strategies start with the SFT policy and use it as the frozen
   reference. With `merge_sft`, the runner merges SFT into a BF16 or FP32 base
   and trains a fresh adapter. Disabling that adapter recovers the SFT reference.
   With `peft_ref_adapter`, the policy continues training the SFT adapter as
   `default` and TRL evaluates the preference reference through a frozen `ref`
   copy. This shares the base weights and supports keeping them in 4-bit.
   Sigmoid DPO uses beta 0.1, a learning rate of 5e-6, and one epoch for a short
   preference update. `dpo_metrics.json` includes losses, reward margins, and the
   fraction of pairs where the chosen response earned a higher reward.
3. **Export and inference.** Each stage writes its policy adapter and tokenizer
   under `adapter/`. A `merge_sft` DPO adapter records the SFT parent in
   `feedback_adapter.json`. Inference and export use that parent to reconstruct the
   SFT weights before applying DPO. A `peft_ref_adapter` policy attaches directly
   to the original base. The merged export contains standalone Hugging Face model
   and tokenizer files for Phase 7 serving with vLLM.

### Offline verification

```sh
.venv/bin/python scripts/run_sft_train.py --tiny-smoke
.venv/bin/python scripts/run_dpo_train.py --tiny-smoke
.venv/bin/python scripts/run_dpo_train.py --tiny-smoke --reference-strategy peft_ref_adapter
.venv/bin/pytest tests/test_phase5_training.py
```

Each smoke run creates a local Qwen2 checkpoint and tokenizer, uses 14 training
and 2 validation rows per stage from the Phase 4 offline builder, and trains for
two optimizer steps per stage on CPU. The CLI uses a temporary directory by
default. Pass `--output-dir` to retain the checkpoints, metrics, and local inputs.
The tiny model verifies the pipeline mechanics.

### Production runs and SFT ablations

The training CLIs read paths from flags or from the exported `ALIX_STORAGE_DIR`
environment variable, which defaults to `./storage`. Export `HF_HOME` to select a
Hugging Face cache. Tracking uses the YAML `wandb_project` when `use_wandb` is
enabled and the process has a non-empty `WANDB_API_KEY` or sets `WANDB_MODE=offline`.
Supply settings through
flags and process environment variables. Use Linux CUDA with bitsandbytes for
4-bit runs.

```sh
configs=projects/feedback_finetune/configs
.venv/bin/python scripts/run_sft_train.py --config "$configs/sft_qwen25_7b_qlora.yaml" \
  --output-dir storage/artifacts/feedback_finetune/sft
.venv/bin/python scripts/run_dpo_train.py --config "$configs/dpo_qwen25_7b_lora.yaml" \
  --sft-adapter storage/artifacts/feedback_finetune/sft/adapter \
  --output-dir storage/artifacts/feedback_finetune/dpo
.venv/bin/python scripts/run_sft_train.py --sweep --dry-run-plan
.venv/bin/python scripts/run_sft_train.py --sweep --only-run sft_low_rank_r8
```

To run 4-bit DPO, set `reference_strategy: peft_ref_adapter` and
`quantization.use_4bit: true` in the DPO YAML. For a nondefault Phase 4 export, pass
`--dataset-dir` to each trainer or give explicit `--train-jsonl` and `--val-jsonl` paths.

The sweep varies one factor at a time using the same data and seed.

| Run | Learning rate | Rank / alpha | Epochs | What it tests |
| --- | ---: | ---: | ---: | --- |
| `sft_baseline_r16_lr2e4_ep2` | 2e-4 | 16 / 32 | 2 | Moderate capacity and time to learn the five-slot format |
| `sft_low_lr_5e5` | 5e-5 | 16 / 32 | 2 | Slower convergence and possible underfitting |
| `sft_high_lr_5e4` | 5e-4 | 16 / 32 | 2 | Faster convergence versus instability and forgetting |
| `sft_low_rank_r8` | 2e-4 | 8 / 16 | 2 | Efficiency with half the adapter capacity |
| `sft_high_rank_r32` | 2e-4 | 32 / 64 | 2 | More capacity and the corresponding validation overfitting risk |
| `sft_epochs_3` | 2e-4 | 16 / 32 | 3 | Whether another pass improves validation loss or raises it |

The rank runs keep alpha/rank at 2, so they vary adapter capacity at the same
scaling. The 2,048-token limit controls memory and may truncate long completions.
Compare the six runs on the shared validation split before using the held-out
Phase 4 evaluation prompts.

### Merge and generate

```sh
.venv/bin/python scripts/export_merged_model.py \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --adapter storage/artifacts/feedback_finetune/dpo/adapter \
  --output-dir storage/artifacts/feedback_finetune/merged \
  --torch-dtype bfloat16
```

Use the original unquantized base model for export. Supply `--sft-adapter` if you
move the SFT parent and the adapter's relative path no longer resolves. When
`--base-model` points directly to the premerged SFT weights, pass
`--base-is-merged-sft` for a `merge_sft` DPO adapter.

```python
from projects.feedback_finetune.training import FeedbackGenerator

generator = FeedbackGenerator("storage/artifacts/feedback_finetune/merged")
chat = [{"role": "user", "content": "[Task: spoken_correction | Learner CEFR: A2]\nI go yesterday."}]
feedback = generator.generate(chat, max_new_tokens=256)
batch = generator.generate([chat, chat], max_new_tokens=256)
```

`FeedbackGenerator` also accepts the original base identifier with an
`adapter_path`. For a Phase 4 record, pass its full system and user prompt to
apply the same task instructions used during training.

## Held-out format and preference evaluation (Phase 6)

Use the Phase 4 `eval_test_100.jsonl`. The evaluator verifies exactly one prediction
per held-out sample for each model. It scores the five-slot rubric against the
record's task and target CEFR, then reports pass rates, mean subcheck scores,
violation counts, and percentage-point differences in `format_eval_report.md`
and `format_eval_report.json`.

```sh
DATA=./storage/datasets/feedback_finetune
ARTIFACTS=./storage/artifacts/feedback_finetune
BASE=Qwen/Qwen2.5-7B-Instruct

.venv/bin/python scripts/run_feedback_eval.py run \
  --eval-jsonl "$DATA/eval_test_100.jsonl" --output-dir "$ARTIFACTS/evaluation" \
  --base-model "$BASE" --sft-adapter "$ARTIFACTS/sft/adapter" \
  --dpo-model "$ARTIFACTS/merged" --torch-dtype bfloat16
```

Use `--dpo-adapter` with the original base for an unmerged policy. If the adapter's
recorded parent has moved, use `--dpo-sft-parent`. The local generator batches prompts
and records elapsed batch latency per sample. For a remote model, pass
`--<tag>-model`, `--<tag>-endpoint` with the full API root, and, if needed,
`--<tag>-api-key-env` with the name of the key's environment variable. Tags are
`base`, `sft`, and `dpo`. Generation saves a `<tag>_outputs.jsonl` file for each model.
Provide `--predictions-dir` to reuse any existing output files, omitting the generation
flags for those tags. Phase 6 CLIs use exported environment variables for credentials.

### Blinded review and unblinding

Give reviewers `blind_review_ui.html` or `blind_sheet_public.jsonl`. Keep
`blind_key_secret.json` and the raw model predictions private. A seeded independent
coin flip assigns A and B for each item. For human review, choose a private `--seed`
once and reuse it for the same pack. Model labels are redacted from reviewer-visible
text. Open the HTML in a browser and use keys **1**, **2**, and **3** for A, tie, and B.
The page saves votes and optional notes in localStorage when the browser permits it.
Export `votes.jsonl` for a durable copy. Submit one reviewer's file per scoring run.

```sh
EVAL="$ARTIFACTS/evaluation"
.venv/bin/python scripts/run_feedback_eval.py score --votes votes.jsonl \
  --blind-key "$EVAL/blind_key_secret.json" --blind-sheet "$EVAL/blind_sheet_public.jsonl" \
  --output-dir "$EVAL"
```

With `DEEPSEEK_API_KEY` exported, add `--judge` to the evaluation command or run:

```sh
.venv/bin/python scripts/run_feedback_eval.py judge \
  --blind-sheet "$EVAL/blind_sheet_public.jsonl" --blind-key "$EVAL/blind_key_secret.json" \
  --output-dir "$EVAL"
```

The judge receives the blinded learner task and candidate replies twice and reverses
their order on the second call. A decisive winner requires both orders to pick the
same reply. The reports give win rates among decisive votes, a preference score with
half credit for ties, a 95% Wilson interval on decisive votes, position A's share of
decisive votes, and task-level counts and rates. The judge report also counts
inconsistent verdicts and pairs where both passes favored the same position. Human
and judge votes each have their own output report.

## Serving benchmark (Phase 6)

Use a Linux CUDA host for managed vLLM and W8A8 calibration. Use the same merged
checkpoint for native Transformers and full-precision vLLM. The following command
calibrates the INT8 copy on SFT training chats, then runs HF, BF16 vLLM and INT8 vLLM
one backend at a time. Install compatible GPU builds of `vllm` and `llmcompressor` on
the GPU host or use the Colab runner below. [W8A8 calibration guide](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/quantization_w8a8_int8/)

```sh
.venv/bin/python scripts/run_vllm_benchmark.py \
  --eval-jsonl "$DATA/eval_test_100.jsonl" --checkpoint "$ARTIFACTS/merged" \
  --int8-checkpoint "$ARTIFACTS/merged_w8a8" --calibration-jsonl "$DATA/sft_train.jsonl" \
  --output-dir "$ARTIFACTS/benchmark" --concurrency 1 4 8 16
```

Omit `--calibration-jsonl` to reuse an existing INT8 export. Use `--precision fp16`
on an FP16 host. For existing servers, use `--vllm-url` and `--int8-url` with the
corresponding `--vllm-model` and `--int8-model` names. The two endpoints use the token
from `--api-key-env` (default `VLLM_API_KEY`). Use `--skip-hf` for server-only runs
and `--tokenizer` to supply exact tokenization for endpoints without usage counters.
`build_vllm_serve_command()` can also target a prequantized bitsandbytes INT8 model,
or select FP8 weights or KV cache for a separate experiment. [vLLM serve options](https://docs.vllm.ai/en/stable/cli/serve/)

The benchmark applies the same prompts at each concurrency. Warmup sends up to four
requests by default, then the timed run starts with all prompts. Prefix caching is
enabled for managed vLLM; use `--disable-prefix-caching` for an uncached comparison.
HF uses one native generation worker and includes time queued at that worker in
request latency. vLLM TTFT measures the first visible SSE text. TPOT divides time from
first text to stream completion by the number of output tokens after the first, with
a denominator of at least one. Streams without usage use the tokenizer if configured
and whitespace/CJK pieces otherwise. Format checks run on the measured responses
after the timed load.

`vllm_benchmark_report.md` and `.json` include TTFT P50/P95, TPOT P50, E2E P50/P95,
output tokens/s, requests/s, and format pass rates for every backend and load.
Matched-concurrency comparisons give throughput speedup, P95 latency reduction,
the format pass-rate difference, and the P95 SLA verdict. The INT8 versus
full-precision vLLM row measures format retention on the same held-out prompts.

## Phase 7 Colab GPU run

Open the [Phase 7 Colab runner](../../notebooks/alix_phase7_colab_gpu_runner.ipynb)
in a Colab A100 or L4 runtime. Provide a Git URL/ref containing Phase 6 or a checkout
in the notebook's Drive source directory. Run the eight Python cells in order.
The runner builds and audits the HF dataset, trains the anchor and two SFT
ablations, trains and merges DPO, evaluates all three policies, and runs the
serving benchmark. L4 uses one-example training batches and 4-bit DPO with a frozen
PEFT reference to fit the smaller device. A100 uses the Phase 5 merged-SFT reference
config. W&B uses a Colab secret when available and writes offline logs otherwise.

Drive stores datasets, LoRA adapters, reports, and logs under the run ID. The
HF cache and temporary merged/INT8 serving weights use the Colab local SSD at
`/content/alix_runtime`; standalone exports are not retained in Drive. The runner
verifies the private `phase7_results_bundle.tar.gz` on Drive before the last cell
releases the GPU by default. Set `AUTO_UNASSIGN_GPU = False` to retain the live
runtime. The archive contains adapters, configuration, reports, votes when
generated, and the blind key.
