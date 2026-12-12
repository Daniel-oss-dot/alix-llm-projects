# Alix English Learning Feedback Fine-tuning

Phase 4 builds supervised fine-tuning and preference datasets for `essay_feedback`,
`spoken_correction`, and `grammar_explanation`. Each task uses five ordered bilingual
sections with a CEFR badge, a source-grounded contrast, an explanation, an example,
and an actionable exercise. Qwen2.5 LoRA/QLoRA training, DPO optimization, and vLLM
benchmarks are planned separately.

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
