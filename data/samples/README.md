# Sample data

Reserve this directory for small, synthetic, redistributable examples used by tests
and tutorials. Phase 0 does not require a dataset.

Do not commit learner information, private conversations, licensed corpora, model
weights, or generated training sets here. Put full datasets under the configured
`ALIX_STORAGE_DIR/datasets`; put generated outputs under its `artifacts` directory.
Future sample additions should document their schema, provenance, and license.

## Phase 1 knowledge corpus

`knowledge_corpus/` contains original synthetic educational material authored for
this project: 16 grammar guides, 14 scenario dialogues and 16 IELTS-style practice
items. These are redistributable project examples, with no learner records,
licensed textbook excerpts or real exam questions. No separate third-party corpus
license applies; distribution follows the repository's applicable terms.

Each UTF-8 JSONL line is a `KnowledgeDocument`: `doc_id`, `source_type`, `title`,
`cefr_level`, `grammar_tags`, `topic_tags`, `content_markdown`, `version_note`.
Chinese explanations accompany original English examples and practice tasks.
Four Markdown sections per document yield 184 default chunks. CEFR labels are
pedagogical difficulty choices, not certified curriculum alignment. Band-oriented
sample answers illustrate possible development; they are not scored scripts,
official IELTS endorsements, live/predicted exam content or score guarantees.

The two multi-document topics are AI/education and environmental responsibility.
Register contrasts explicitly scope contractions to Speaking versus Academic
Writing, and collective-noun agreement to British versus American usage. Advice
about medical, banking, travel and housing scenarios teaches communication; actual
clinical decisions, product terms and legal entitlements require current local
information. Sample personal stories are fictional and should be replaced with
learners' own experiences.

The benchmark's fixed prompts and relevant-document labels live in
`scripts/ingest_and_query_kb.py`. Retrieval uses only query/chunk content and
metadata; evaluation labels never enter scoring. The small development benchmark
does not establish unseen-query performance. See the
[tutor guide](../../projects/tutor_agent/README.md) for metric definition and usage.


`eval_preview_20.jsonl` is a deterministic, authored development preview: five learner
queries per Phase 3 category. Expected document IDs are evaluator-only relevance labels.
Some records include fixed response snapshots and seed pass/fail labels for calibration;
these are explicitly pending independent human review. They are not real learner data
or proof of human-judge agreement. Export all 300 items with `scripts/run_tutor_eval.py
--offline`; generated full datasets and reports belong under ignored storage.

## Phase 4 feedback previews

`feedback_sft_preview_15.jsonl` shows five ChatML examples per feedback task.
`feedback_dpo_preview_9.jsonl` shows three conversational preference pairs per task.
Both files were generated from original synthetic curriculum fixtures. See the
[feedback dataset guide](../../projects/feedback_finetune/README.md) for schemas and
regeneration commands.
