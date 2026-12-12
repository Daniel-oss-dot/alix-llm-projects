# Phase 6 Engineering Specification: 100-Item Format & Double-Blind Preference Evaluation, vLLM Continuous Batching + INT8 Benchmark & Colab A100 Runner

## 1. Objective
Implement the complete **Evaluation, Serving Benchmark, and Cloud GPU Automation** layer for **Project 2 (`projects/feedback_finetune`)**, completing 100% of the repository codebase prior to live Colab `A100/L4` GPU execution in Phase 7:
1. **100-Item Held-Out Format Compliance & Double-Blind Preference Evaluation (`projects/feedback_finetune/evaluation/`)**:
   - Batch generation & format compliance scoring across **`base`**, **`sft`**, and **`dpo`** checkpoints/endpoints on Phase 4's disjoint `eval_test_100.jsonl` using `validate_feedback_format()` (quantifying the Base ~62% -> SFT ~91%+ format pass-rate jump with per-task & violation breakdowns).
   - **Randomized Double-Blind A/B Pack + Interactive HTML Workbench (`blind_review_ui.html`)**: Randomizes `Option A` vs `Option B` (`50/50` coin flip, storing the secret key in `blind_key_secret.json`) and exports a zero-dependency interactive single-file HTML annotation UI with keyboard shortcuts (`1`/`2`/`3`), `localStorage` autosave, and 1-click `votes.jsonl` download for genuine human blind evaluation.
   - **Position-Swapped Pairwise `LLM-as-a-Judge` (`PositionSwappedLLMJudge`)**: Evaluates each `(SFT, DPO)` pair twice in both `(A=SFT, B=DPO)` and swapped `(A=DPO, B=SFT)` orders via independent `deepseek-chat`, counting a win ONLY when both orders agree (recording `"tie"` on order-flipping inconsistency to eliminate LLM Position Bias!).
   - **Statistical Unblinding (`score_blind_votes`)**: Computes DPO win rate (excluding ties and half-credit ties), **95% Wilson confidence interval**, per-task breakdown, and position-bias diagnostics.
2. **`vLLM` Continuous Batching + INT8 Quantization Serving Benchmark (`projects/feedback_finetune/benchmark/`)**:
   - Benchmarks **Hugging Face native generation** vs **`vLLM` Continuous Batching (BF16/FP16)** vs **`vLLM` + INT8 Quantization** across configurable concurrencies (`1, 4, 8, 16`) with explicit warmup exclusion.
   - Measures streaming **`TTFT` (P50/P95)**, **`TPOT` (P50)**, **`E2E Latency` (P50/P95)**, **`Output Throughput (tokens/s)`**, **`RPS`**, **`Speedup Ratio`**, and **post-quantization format pass-rate retention** (ensuring INT8 speed gains do not silently corrupt 5-slot format compliance!).
   - Includes INT8 export/launch helper (`quantize_and_serve.py`) documenting and generating standard `vllm serve` commands (supporting W8A8 `compressed-tensors` / `llmcompressor` INT8 and `--quantization bitsandbytes` / `fp8` options).
3. **Turnkey Google Colab `A100 / L4` GPU Execution Notebook (`notebooks/alix_phase7_colab_gpu_runner.ipynb`)**:
   - Valid NBFormat v4 Jupyter Notebook orchestrating the entire GPU run on Google AI Pro Colab (`A100 40GB` / `L4 22.5GB`), persisting checkpoints & reports to Google Drive, logging to W&B, running the `vLLM` server + INT8 benchmark in-instance, packaging results into `phase7_results_bundle.tar.gz`, and calling `google.colab.runtime.unassign()` at completion so zero Colab Compute Units are wasted idle.

---

## 2. Files & Modules to Implement

```text
notebooks/
└── alix_phase7_colab_gpu_runner.ipynb           # Valid NBFormat v4 turnkey Colab A100/L4 runner
projects/
└── feedback_finetune/
    ├── README.md                                # Updated with Phase 6 evaluation, vLLM benchmark & Colab instructions
    ├── evaluation/
    │   ├── __init__.py
    │   ├── models.py                            # GenerationOutputRecord, FormatEvalReport, BlindPairPublic, BlindVoteRecord, PreferenceEvalReport
    │   ├── format_eval.py                       # evaluate_format_compliance(), compare_model_formats(), generate_predictions_via_api_or_local()
    │   └── blind_eval.py                        # create_double_blind_pack() + HTML UI generator + PositionSwappedLLMJudge + score_blind_votes()
    └── benchmark/
        ├── __init__.py
        ├── models.py                            # RequestMetric, ConcurrencyRunSummary, ServingBenchmarkReport
        ├── quantize_and_serve.py                # build_vllm_serve_command() + W8A8 INT8 calibration recipe helper
        └── vllm_benchmark.py                    # Async streaming OpenAI-compatible vLLM load generator (TTFT/TPOT/tokens-per-sec) + HF baseline runner + Markdown/JSON report writer
scripts/
├── run_feedback_eval.py                         # CLI for 100-item generation, format comparison, blind HTML pack creation, swapped DeepSeek judging & vote unblinding
└── run_vllm_benchmark.py                        # CLI for HF vs vLLM Continuous Batching + INT8 throughput/latency benchmark
tests/
└── test_phase6_eval_and_benchmark.py            # Comprehensive offline unit tests covering format comparison, blind pack/HTML/Wilson CI, position-swapped judge, async SSE vLLM benchmark, and notebook syntax validation
```

---

## 3. Detailed Component Contracts

### 3.1 Format Compliance Evaluation (`projects/feedback_finetune/evaluation/format_eval.py`)
- `GenerationOutputRecord(BaseModel)`: `sample_id: str`, `model_tag: str`, `task_type: FeedbackTaskType`, `cefr_level: CEFRLevel`, `response: str`, `latency_ms: float = 0.0`, `output_tokens: int = 0`.
- `evaluate_format_compliance(outputs: list[GenerationOutputRecord], eval_records: list[EvalTestRecord]) -> FormatEvalReport`:
  - Matches by `sample_id` (verifying 1-to-1 coverage against the supplied `eval_records`).
  - Runs Phase 4's `validate_feedback_format(out.response, rec.task_type, rec.target_cefr)` on every output.
  - Computes overall `pass_rate`, `mean_subcheck_score`, `by_task_pass_rate` (`essay_feedback`, `spoken_correction`, `grammar_explanation`), `by_cefr_pass_rate`, and `violation_counts` Counter.
- `compare_model_formats(reports: dict[str, FormatEvalReport]) -> str`:
  - Produces a clean Markdown comparison table (`Base` vs `SFT` vs `DPO`) highlighting `sft_vs_base_delta` and `dpo_vs_sft_delta` (verifying DPO preserves SFT's high format pass rate without alignment-tax regression!).
- `generate_predictions_openai_compatible(...)` & `generate_predictions_local(...)`:
  - Generates responses for `eval_test_100.jsonl` against either an OpenAI-compatible endpoint (`vLLM` / `DashScope` / `DeepSeek`) or a local `FeedbackGenerator` checkpoint, saving `<model_tag>_outputs.jsonl`.

### 3.2 Double-Blind A/B Pack, Interactive HTML UI & Position-Swapped Judge (`blind_eval.py`)
- **`create_double_blind_pack(sft_outputs, dpo_outputs, eval_records, output_dir: Path, seed: int = 42) -> tuple[Path, Path, Path]`**:
  - Randomly flips `A/B` assignment per sample using `random.Random(seed)` so roughly 50% have `A=sft, B=dpo` and 50% have `A=dpo, B=sft`.
  - Writes **3 files** to `output_dir`:
    1. `blind_sheet_public.jsonl`: Contains ONLY `blind_id` (`"BLIND-001"`..`"BLIND-100"`), `sample_id`, `task_type`, `cefr_level`, `user_prompt`, `option_a`, `option_b` — **ZERO mention of `"sft"` or `"dpo"` anywhere in this file!**
    2. `blind_key_secret.json`: Maps `blind_id -> {"A": "sft"|"dpo", "B": "dpo"|"sft", "sample_id": ...}`.
    3. `blind_review_ui.html`: Self-contained offline HTML5 + vanilla JS/CSS workbench embedding `blind_sheet_public` data (never `blind_key_secret`!), displaying progress bar (`0 / N`), task & CEFR tags, learner prompt, side-by-side `候选回复 A` vs `候选回复 B`, buttons (`选 A 更好 [键1]`, `平局 Tie [键2]`, `选 B 更好 [键3]`, optional reason note), `localStorage` persistence, and a `导出 votes.jsonl` download button!
- **`PositionSwappedLLMJudge`**:
  - Uses `LLMClientRouter` (`default provider = LLMProvider.DEEPSEEK`, model `deepseek-chat`, `temperature=0.0`) to judge pedagogical quality on 4 criteria: (1) accurate error diagnosis grounded in student text, (2) supportive coach tone vs preachy/blunt tone, (3) CEFR-appropriate explanation & example difficulty, (4) actionable practice drill & format completeness.
  - **Bidirectional Swap Protocol**:
    - Pass 1 judges `(Option A = pair.option_a, Option B = pair.option_b)` -> returns `"A" | "B" | "tie"`.
    - Pass 2 judges `(Option A = pair.option_b, Option B = pair.option_a)` -> returns `"A" | "B" | "tie"`.
    - Maps Pass 2 back to original orientation: if Pass 1 and Pass 2 pick the **exact same underlying response**, emit that winner (`"A"` or `"B"`); if they disagree (position bias detected!) or both say `"tie"`, emit `"tie"` and set `position_consistent = False`!
- **`score_blind_votes(votes: list[BlindVoteRecord], blind_key: dict) -> PreferenceEvalReport`**:
  - Unblinds votes, computes `dpo_wins`, `sft_wins`, `ties`, `dpo_win_rate_excl_ties` (`dpo_wins / max(1, dpo_wins + sft_wins)`), `dpo_preference_score` (`(dpo_wins + 0.5 * ties) / total`), **95% Wilson score interval** (`wilson_ci_95(successes, trials)`), `position_a_win_rate`, and per-task win rates.

### 3.3 `vLLM` Streaming Serving Benchmark & INT8 Helper (`projects/feedback_finetune/benchmark/`)
- **`benchmark_openai_streaming_endpoint(...)`**:
  - Uses `httpx.AsyncClient` (`stream("POST", f"{base_url}/chat/completions", json={..., "stream": True, "stream_options": {"include_usage": True}})`) with `asyncio.Semaphore(concurrency)`.
  - Runs `warmup_requests` (default `min(4, num_prompts)`) first and **excludes warmup timings** from steady-state throughput & latency percentiles!
  - Parses SSE `data: {...}` lines until `data: [DONE]`:
    - Records exact `ttft_ms` on the first chunk carrying non-empty `delta.content`.
    - Counts output tokens from final `usage.completion_tokens` if provided by `vLLM`, else accurate fallback token count via tokenizer / whitespace+CJK piece count.
    - Computes `tpot_ms = (end_ts - first_token_ts) * 1000 / max(1, output_tokens - 1)` and `e2e_latency_ms`.
    - Optionally runs `validate_feedback_format()` on every completed response to record **`format_pass_rate_under_load`** (proving INT8 quantization + Continuous Batching retains format quality!).
  - Aggregates `ConcurrencyRunSummary` (`backend_label`, `concurrency`, `num_requests`, `wall_time_s`, `output_tokens_per_sec`, `requests_per_sec`, `ttft_p50_ms`, `ttft_p95_ms`, `tpot_p50_ms`, `e2e_p50_ms`, `e2e_p95_ms`, `format_pass_rate`).
- **`compare_serving_runs(baseline: ConcurrencyRunSummary, candidate: ConcurrencyRunSummary, sla_p95_ms: float = 3000.0) -> ServingBenchmarkReport`**:
  - Computes `throughput_speedup = candidate.output_tokens_per_sec / baseline.output_tokens_per_sec`, `p95_latency_reduction_pct`, `format_retention_delta`, and `sla_passed = candidate.e2e_p95_ms <= sla_p95_ms`.
- **`quantize_and_serve.py`**:
  - `build_vllm_serve_command(...) -> list[str]`: Builds clean `vllm serve` CLI invocations for both `bf16` and `int8` (`--quantization compressed-tensors` / `--quantization bitsandbytes` / `--kv-cache-dtype fp8`, `--max-model-len 2048`, `--gpu-memory-utilization 0.90`, `--enable-prefix-caching`), plus provides a clean `llmcompressor` W8A8 INT8 SmoothQuant/GPTQ one-shot calibration helper function (`export_w8a8_int8_for_vllm`, importing `llmcompressor` lazily on GPU servers).

### 3.4 Turnkey Google Colab `A100 / L4` Notebook (`notebooks/alix_phase7_colab_gpu_runner.ipynb`)
- Must be a valid JSON `.ipynb` (`nbformat: 4, nbformat_minor: 5`) with clear Chinese+English Markdown instructions and clean Python code cells:
  - Cell 1: Verify GPU (`A100` / `L4`), check `bf16` support, mount Google Drive (`/content/drive/MyDrive/alix_finetune_artifacts`), configure `HF_HOME` and `WANDB_API_KEY` (via Colab `userdata` secrets with graceful offline W&B fallback if not set!).
  - Cell 2: Clone/sync repo & install GPU packages (`peft`, `trl`, `bitsandbytes`, `wandb`, `vllm`, `llmcompressor`).
  - Cell 3: Build/verify the 5,000 SFT + 1,200 DPO + 100 Held-Out Test Set (`scripts/build_feedback_dataset.py --source hf`).
  - Cell 4: Run Stage-1 SFT Anchor (`sft_qwen25_7b_qlora.yaml`) + targeted ablation comparison runs from `sft_sweep_matrix.yaml`, saving metrics & checkpoints directly to Google Drive.
  - Cell 5: Run Stage-2 DPO (`dpo_qwen25_7b_lora.yaml`) initialized from Stage-1 SFT adapter + export merged checkpoint (`scripts/export_merged_model.py`).
  - Cell 6: Run 100-item held-out evaluation (`Base` vs `SFT` vs `DPO` format pass-rate comparison + generate `blind_review_ui.html` & optional swapped Judge report via `scripts/run_feedback_eval.py`).
  - Cell 7: Run Native HF Baseline vs `vLLM` (Continuous Batching + INT8 quantization) throughput & latency benchmark (`scripts/run_vllm_benchmark.py`), generating `vllm_benchmark_report.md`.
  - Cell 8: Bundle all adapters, metrics JSONs, Markdown reports, and `blind_review_ui.html` into `/content/drive/MyDrive/alix_finetune_artifacts/phase7_results_bundle.tar.gz`, verify archive integrity, and execute `google.colab.runtime.unassign()` (guarded by `AUTO_UNASSIGN_GPU = True` flag!) to immediately stop billing Compute Units!

### 3.5 Unit Tests (`tests/test_phase6_eval_and_benchmark.py`)
1. `evaluate_format_compliance` & `compare_model_formats`: Synthetic 20-sample Base (~60% valid) vs SFT (95% valid) vs DPO (95% valid) verifies exact pass-rate delta math and violation breakdown.
2. Double-blind pack & HTML UI test:
   - Verifies `blind_sheet_public.jsonl` and `blind_review_ui.html` contain **ZERO leak** of `"sft"` / `"dpo"` model labels (`option_a` and `option_b` are randomized ~50/50), while `blind_key_secret.json` unblinds 100% accurately!
   - Verifies `score_blind_votes` computes exact DPO win rate (`72%` on fixture votes) and valid 95% Wilson CI (`0 < low < 0.72 < high < 1`).
3. `PositionSwappedLLMJudge` test (with mocked `LLMClientRouter`):
   - Consistent preference across both `(A,B)` and `(B,A)` orders records true winner.
   - Order-biased judge that always picks `"A"` in both passes is caught and recorded as `"tie"` (`position_consistent == False`)!
4. `vLLM` streaming benchmark test (using mock `httpx.MockTransport` / `AsyncBaseTransport` emitting realistic multi-chunk OpenAI SSE `data: {...}` frames + `data: [DONE]`):
   - Verifies warmup exclusion, exact `TTFT`, `TPOT`, `output_tokens_per_sec`, `format_pass_rate_under_load`, and `~3x` speedup calculation in `compare_serving_runs`.
5. Notebook validation test:
   - Loads `notebooks/alix_phase7_colab_gpu_runner.ipynb` as JSON, verifies `nbformat == 4`, verifies every code cell compiles cleanly via `ast.parse` (stripping any `!` / `%` magic lines if used, or using pure Python `subprocess.run` cells so `ast.parse` validates 100% of every cell!), verifies `runtime.unassign()` safeguard is present, and verifies zero personal local paths.
6. Subprocess CLI tests for `scripts/run_feedback_eval.py` and `scripts/run_vllm_benchmark.py` isolated from root `.env`.

---

## 4. Acceptance Criteria
- `.venv/bin/pytest` passes 100% across all Phases 0–6.
- `.venv/bin/ruff check .` passes with 0 errors.
- Notebook `notebooks/alix_phase7_colab_gpu_runner.ipynb` passes JSON schema and Python AST syntax verification.
- Zero personal machine paths (`/Volumes/...` or `/Users/...`) in any repository file.
