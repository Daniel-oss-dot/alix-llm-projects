# Phase 4 Engineering Specification: 5,000-Sample SFT Dataset, Cleaning Funnel, DPO Preference Pairs & 100-Sample Held-Out Benchmark

## 1. Objective
Implement the complete, reproducible **Data Engineering Pipeline** for **Project 2 (`projects/feedback_finetune`)**, strictly aligned with the Alix English Learning Feedback Fine-Tuning architecture:
1. **Three Pedagogical Feedback Tasks (`FeedbackTaskType`)**:
   - `essay_feedback` (作文批改反馈)
   - `spoken_correction` (口语表达纠错)
   - `grammar_explanation` (语法讲解)
2. **Real Public Corpus Grounding + Optional API Distillation**:
   - Pull authentic English learner inputs from public Hugging Face corpora (`grammarly/coedit` real learner grammatical error/revision pairs and `chillies/IELTS-writing-task-2-evaluation` real IELTS writing prompts & student essays, cached under `HF_HOME` on external storage) combined with structured CEFR A1–C2 grammar confusion scenarios, plus a deterministic `--offline` seed mode for fast CI/unit tests.
   - Support optional live **DeepSeek / DashScope API distillation** (`--distill-limit N`) to enrich real LLM-authored gold responses alongside rule-guided structured synthesis over real corpus error diffs.
3. **Multi-Stage Data Cleaning Funnel (`> 7,500` raw candidates -> exact `5,000` high-purity SFT records)**:
   - Stage 1: Exact normalization deduplication (case/whitespace/punctuation normalized SHA-256).
   - Stage 2: Near-duplicate filtering via **character/word 3-gram MinHash / Shingle Jaccard similarity** (`threshold = 0.82`) to eliminate repetitive template clones.
   - Stage 3: Length & token-budget filtering (input/output character & estimated token bounds, rejecting trivial 1-word edits or truncated outputs).
   - Stage 4: Strict **Alix Pedagogical Format & Quality Validator** (`validate_feedback_format`) checking all 5 required task-specific rubric slots, `[CEFR: <level>]` badge, concrete error-to-fix pairs, bilingual explanation ratio, and absence of meta-refusal/placeholder leakage.
   - Stratified **9:1 Train/Val Split**: **4,500 `sft_train.jsonl`** + **500 `sft_val.jsonl`** balanced across the 3 tasks and CEFR levels, formatted in standard Hugging Face / Qwen2.5 ChatML `messages` (`system`, `user`, `assistant`) with compact task system prompt.
4. **DPO Preference Dataset (`1,200` `(prompt, chosen, rejected)` triples -> `1,080` train + `120` val)**:
   - `chosen`: Warm, encouraging, pedagogically scaffolded feedback explaining *why* the error occurs, matched to the learner's CEFR level, passing 100% of rubric rules.
   - `rejected`: Realistic **hard negatives** (NOT garbage random strings! Includes SFT-style failure modes: blunt/preachy mechanical corrections without root-cause explanation, CEFR-mismatched overly academic C2 vocabulary for A2/B1 learners, or subtle rubric-drift responses missing the actionable drill / error-type tag).
5. **Strictly Disjoint 100-Item Held-Out Evaluation Set (`eval_test_100.jsonl`)**:
   - **100 real test prompts** (34 `essay_feedback`, 33 `spoken_correction`, 33 `grammar_explanation`) verified to have **ZERO exact or near-duplicate overlap** (`Jaccard < 0.65`) with `sft_train`, `sft_val`, or `dpo_train`!

---

## 2. Files & Modules to Implement

```text
data/
└── samples/
    ├── feedback_sft_preview_15.jsonl     # 15-item SFT preview (5 per task) committed to Git
    └── feedback_dpo_preview_9.jsonl      # 9-item DPO preview (3 per task) committed to Git
projects/
└── feedback_finetune/
    ├── __init__.py
    ├── README.md                         # Updated with Phase 4 data schema, funnel stats & usage
    └── data/
        ├── __init__.py
        ├── models.py                     # FeedbackTaskType, RawLearnerRecord, SFTRecord, DPORecord, EvalTestRecord, FunnelReport
        ├── rubric.py                     # Compact inference system prompt + 5-slot format specification + validate_feedback_format()
        ├── sources.py                    # HuggingFace streaming/cached loaders (CoEdIT + IELTS Writing) + CEFR grammar confusion generator + offline fixture builder
        ├── deduplication.py              # Exact normalized hash dedup + MinHash / 3-gram Jaccard near-duplicate filter
        ├── builder.py                    # End-to-end funnel pipeline: raw pool -> clean -> 100 held-out test -> 5000 SFT (4500/500 9:1) -> 1200 DPO + optional LLM distillation
        └── inspection.py                 # Dataset leakage auditor (train vs val vs test disjointness) & summary statistics formatter
scripts/
└── build_feedback_dataset.py             # CLI pipeline (--source {hf,offline}, --sft-total 5000, --dpo-total 1200, --eval-total 100, --distill-limit N, --distill-provider deepseek)
tests/
└── test_phase4_feedback_data.py          # Comprehensive unit tests for rubric validator, MinHash/Jaccard dedup, 9:1 split, zero-leakage guard, and CLI
```

---

## 3. Detailed Component Contracts

### 3.1 Alix Pedagogical Rubric & Format Validator (`projects/feedback_finetune/data/rubric.py`)
- **Compact System Prompt (`COMPACT_SYSTEM_PROMPT`)**:
  - Keep concise (~90–140 words) naming the 3 supported tasks and Alix structured pedagogical style, WITHOUT pasting giant 1,000-token few-shot templates (so raw base models show realistic ~55%–70% format drift while SFT models internalize the exact 5-slot structure to achieve >90% pass rate!).
  - Include explicit task header instruction in the user prompt metadata block (`[Task: essay_feedback | Learner CEFR: B1]` etc.) so the fine-tuned model knows which 5-slot schema to emit.
- **Exact 5-Slot Schemas Verified by `validate_feedback_format(text: str, task_type: FeedbackTaskType, target_cefr: CEFRLevel | None = None) -> FormatCheckResult`**:
  - `FormatCheckResult(BaseModel)`: `passed: bool`, `score: float` (`0.0..1.0` fraction of sub-checks passed), `missing_slots: list[str]`, `violations: list[str]`.
  - Required headings & structural markers per `task_type` (must appear in exact pedagogical order!):
    1. `essay_feedback`:
       - `### 【整体诊断 Overall Assessment】`
       - `### 【核心问题定位 Key Issues】`
       - `### 【规则与原因解析 Why It Matters】`
       - `### 【高分地道改写 Polished Rewrite】`
       - `### 【下一步微练习 Next-Step Drill】`
    2. `spoken_correction`:
       - `### 【口语诊断 Spoken Diagnosis】`
       - `### 【纠错对比 Error -> Fix】`
       - `### 【母语思维与语法点拨 Grammar & Pragmatics Note】`
       - `### 【地道口语双版本 Natural Upgrades】`
       - `### 【跟读造句微练习 Shadowing Drill】`
    3. `grammar_explanation`:
       - `### 【核心结论 Core Rule】`
       - `### 【正误对比 Contrast Examples】`
       - `### 【语境与易混辨析 Usage & Pitfalls】`
       - `### 【口语高频句型 Spoken Pattern】`
       - `### 【即时自测 Quick Check】`
  - Structural sub-checks required for `passed == True`:
    - All 5 task headings present in exact order, each with non-empty body (`>= 20` chars per section).
    - Contains explicit CEFR badge `[CEFR: A1|A2|B1|B2|C1|C2]` (matching `target_cefr` if supplied).
    - Contains explicit error-to-fix arrow `->` (for `essay_feedback` and `spoken_correction`) or `❌` and `✅` contrast markers (for `grammar_explanation`).
    - Bilingual explanation check: contains both Chinese explanation characters (`>= 30` CJK chars) and English examples (`>= 8` English words).
    - No placeholder leakage (`TODO`, `[insert`, `...` stub lines) and total length within `[220, 2200]` chars.

### 3.2 Real Corpus Extraction & Synthesis (`sources.py` & `builder.py`)
- **`--source hf` (Real Public Corpus Mode)**:
  - Streams/loads from Hugging Face:
    1. `grammarly/coedit` (`train` split, filtering `task == "gec"` and `task == "paraphrase"` / `"clarity"` where `src != tgt` and edit diff is non-trivial!) -> produces 3,000+ raw authentic `spoken_correction` learner inputs with ground-truth native target edits `(learner_src, native_tgt)`!
    2. `chillies/IELTS-writing-task-2-evaluation` (or automatic fallback to a secondary public essay dataset / rich varied essay corpus if a column differs) -> extracts authentic IELTS writing prompts, real student essays (with real learner grammar/coherence flaws and band scores mapped to CEFR `A2..C2`: Band `<5.0 -> A2`, `5.0-5.5 -> B1`, `6.0-6.5 -> B2`, `7.0-7.5 -> C1`, `>=8.0 -> C2`) -> produces 2,500+ raw authentic `essay_feedback` candidates!
    3. Rich **CEFR A1–C2 Grammar Inquiry & Learner Confusion Generator** (combining real CoEdIT learner error pairs across 24 grammar categories with diverse Chinese/bilingual student question phrasings) -> produces 2,500+ distinct raw `grammar_explanation` candidates!
  - Total raw candidate pool before cleaning: **`>= 7,500` raw candidates** (including intentional duplicates, trivial 1-char punctuation edits, overly short/long essays, and noisy samples so the cleaning funnel genuinely filters ~2,500+ noisy/duplicate records down to `5,000` SFT + `100` held-out eval!).
- **High-Quality Grounded Target Feedback Construction**:
  - For every real `(src, tgt)` / `(prompt, essay, band_evaluation)` / `(grammar_category, error_sentence, corrected_sentence)` record:
    - Extract concrete word/phrase diff spans (`SequenceMatcher` token diff!) between `src` and `tgt` (or real essay sentence flaws) to classify real grammatical error types (verb tense, subject-verb agreement, article/determiner, preposition, uncountable noun, word order, collocation, clause connector, modal usage) and generate accurate, sample-specific 5-slot bilingual teaching feedback grounded in the **exact student text** (never generic static boilerplate that ignores the student's actual words!).
  - **Optional Live LLM Distillation (`--distill-limit N`, e.g., `N=30` with `deepseek-chat`)**:
    - Refines `N` stratified records via `LLMClientRouter` (`deepseek-chat` or `qwen-plus`), validates each distilled completion through `validate_feedback_format()`, and tags `"source_mode": "hf+llm_distilled"` vs `"hf_structured"` transparently!

### 3.3 Deduplication, Leakage Prevention & 9:1 Split (`deduplication.py`, `builder.py`, `inspection.py`)
- **Deduplication**:
  - `normalize_for_dedup(text: str) -> str`: lowercases, strips whitespace/punctuation.
  - `NearDuplicateIndex`: Uses word/char 3-gram shingles + **MinHash LSH / bucketed candidate pruning + exact shingle Jaccard verification** (`jaccard_threshold = 0.82`) so deduplicating 8,000+ records runs in **`< 3 seconds`** in pure Python/NumPy without $O(N^2)$ slowdown!
- **Strict Split Order (Zero Leakage Guarantee)**:
  1. Run exact dedup -> length filter -> quality/format filter -> near-dedup across the entire candidate pool.
  2. **First**, carve out the **100 Held-Out Evaluation Samples (`eval_test_100.jsonl`)** stratified across the 3 tasks (`34` essay, `33` spoken, `33` grammar) and verify that **NO remaining training/validation candidate has shingle Jaccard `>= 0.65` with ANY held-out eval prompt** (dropping any close neighbor from the train/val pool!).
  3. **Second**, sample **exact 5,000 SFT records** stratified across the 3 tasks (~1,667 / 1,667 / 1,666) and split **strictly 9:1** (`4,500` `sft_train.jsonl` + `500` `sft_val.jsonl`, stratified by `task_type` and `cefr_level`).
  4. **Third**, construct **1,200 DPO preference pairs** (`1,080` `dpo_train.jsonl` + `120` `dpo_val.jsonl`, derived ONLY from `sft_train` / `sft_val` prompts Respectively — NEVER from `eval_test_100`!) with 3 realistic `rejected` failure types (`"blunt_preachy_tone"`, `"cefr_level_mismatch"`, `"format_slot_drift"`), recorded in `rejection_type` metadata!

### 3.4 Output Artifacts on External Storage (`<datasets_dir>/feedback_finetune/`)
Write to `settings.datasets_dir / "feedback_finetune"`:
- `sft_train.jsonl` (`4,500` rows, standard TRL `messages` list + metadata `sample_id`, `task_type`, `cefr_level`, `source_dataset`)
- `sft_val.jsonl` (`500` rows)
- `dpo_train.jsonl` (`1,080` rows, standard TRL DPO format: `prompt` messages/string, `chosen`, `rejected`, `task_type`, `cefr_level`, `rejection_type`)
- `dpo_val.jsonl` (`120` rows)
- `eval_test_100.jsonl` (`100` rows, disjoint held-out test set with `reference_feedback` + `target_cefr` + `task_type`)
- `funnel_report.json` & `funnel_report.md` (exact counts at each funnel stage: `raw_total`, `dropped_exact_dup`, `dropped_length`, `dropped_quality_format`, `dropped_near_dup`, `dropped_eval_proximity`, `final_sft_train=4500`, `final_sft_val=500`, `final_dpo_train=1080`, `final_dpo_val=120`, `final_eval_test=100`, task & CEFR distribution tables, token length percentiles!).
And commit compact Git previews: `data/samples/feedback_sft_preview_15.jsonl` (15 items) and `data/samples/feedback_dpo_preview_9.jsonl` (9 items).

### 3.5 Unit Tests (`tests/test_phase4_feedback_data.py`)
- Test `validate_feedback_format()` across all 3 task types: passes valid 5-slot outputs; rejects disordered headings, missing `[CEFR: ...]`, missing `->` or `❌/✅`, monolingual text, or stub placeholders.
- Test `NearDuplicateIndex` catches paraphrased/minor-typo near-duplicates (`Jaccard >= 0.82`) while keeping genuinely distinct learner prompts.
- Test full pipeline on `--source offline` (e.g. scaled `--sft-total 200 --dpo-total 60 --eval-total 30` for fast `< 2s` unit testing AND default `9:1` ratio enforcement):
  - Asserts exact 9:1 split (`180` train / `20` val), `100%` format validation pass on `sft_train`, `sft_val`, and `dpo.chosen`.
  - Asserts `0` prompt overlap and max shingle Jaccard `< 0.65` between `eval_test` and (`sft_train ∪ sft_val ∪ dpo_train ∪ dpo_val`) via `audit_dataset_leakage()`.
  - Asserts `dpo_val` prompts never appear in `dpo_train` or `sft_train`.
  - Subprocess CLI test isolated from root `.env` (`ALIX_REQUIRE_MOUNTED_VOLUME=false`) exits `0`.

---

## 4. Acceptance Criteria
- `.venv/bin/pytest` passes 100% across Phase 0 + 1 + 2 + 3 + 4 tests.
- `.venv/bin/ruff check .` passes with 0 errors.
- Running `scripts/build_feedback_dataset.py` produces exact `4500 / 500` SFT, `1080 / 120` DPO, and `100` disjoint eval records with 100% `audit_dataset_leakage` pass.
- Zero hardcoded personal paths (`/Volumes/...` or `/Users/...`) in any repository file.
