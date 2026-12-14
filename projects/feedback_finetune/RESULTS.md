# Phase 7 GPU results

Measured on Google Colab. SFT ablations and DPO trained on an NVIDIA L4 (22 GiB);
evaluation and serving benchmarks ran on an NVIDIA A100-SXM4-80GB. Software:
torch 2.14.0, transformers 5.21.0, peft 0.22.0, trl 1.20.0, vllm 0.35.0,
llmcompressor 0.15.0. Base model: `Qwen/Qwen2.5-7B-Instruct`.

## Data

16,072 raw candidates from `grammarly/coedit` and
`chillies/IELTS-writing-task-2-evaluation` (plus authored grammar supplements)
produced 4,500/500 SFT, 1,080/120 DPO, and 100 held-out rows. The leakage audit
passed with zero exact overlap and a maximum held-out Jaccard of 0.6497.
All 100 held-out rows are corpus-derived (`hf_structured`).

## SFT (4-bit NF4 QLoRA, completion-only loss, 2 epochs)

| Run | LR | Rank / alpha | Trainable params | Train loss | Eval loss | Eval PPL | Token acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_anchor` | 2e-4 | 16 / 32 | 40.4M (0.527%) | 0.1231 | **0.0261** | 1.0265 | 99.30% |
| `sft_low_lr_5e5` | 5e-5 | 16 / 32 | 40.4M (0.527%) | 0.2061 | 0.0345 | 1.0351 | 99.06% |
| `sft_low_rank_r8` | 2e-4 | 8 / 16 | 20.2M (0.264%) | 0.1442 | 0.0277 | 1.0281 | 99.23% |

Each run took about 3.6 h on the L4. Lowering the learning rate to 5e-5 left the
adapter undertrained after two epochs (eval loss +32%). Halving the rank cost only
+6% eval loss with half the trainable parameters. The anchor run was used for DPO.

Eval loss is low because the five-slot rubric makes much of each response
structurally predictable. Format and preference metrics below are the meaningful
quality signals.

## DPO (sigmoid, beta 0.1, LR 5e-6, 1 epoch, frozen SFT reference adapter)

| Metric | Train | Eval |
| --- | ---: | ---: |
| Reward accuracy | 1.000 | 1.000 |
| Reward margin | 5.55 | 5.87 |
| Chosen log-prob | -4.87 | -5.68 |
| Rejected log-prob | -192.3 | -202.9 |

## Held-out format compliance (100 prompts)

| Model | Format pass rate | Mean subcheck score |
| --- | ---: | ---: |
| Base | 0% | 23.0% |
| SFT | **99%** | 99.9% |
| DPO | 97% | 99.7% |

The base model never produced the five-slot structure. SFT fixed it on 99 of 100
prompts. DPO's three failures were missing a concrete error/fix pair in grammar
explanations.

## DPO vs SFT preference (position-swapped DeepSeek judge)

| Outcome | Count |
| --- | ---: |
| DPO wins | 5 |
| SFT wins | 5 |
| Ties (incl. order-inconsistent) | 90 |

DPO win rate among decisive votes: 50% (Wilson 95% CI 23.7%–76.3%).
**No measurable preference difference.**

Root cause: 82 of the 100 DPO responses are byte-identical to the SFT responses,
and the median similarity of the rest is above 98%. The training log explains why.
The synthetic rejected responses were already extremely unlikely under the SFT
policy (log-prob about -192 versus -5 for chosen), so reward accuracy was 1.0
from the start and the loss gave almost no gradient. With LR 5e-6 and one epoch,
the policy barely moved. These were easy negatives.

Next steps for a meaningful DPO stage:

- Build hard negatives by sampling from the SFT model itself and ranking the
  samples (on-policy preference pairs), instead of rule-generated rejections.
- Raise the learning rate (for example 5e-5) or train more epochs, and watch
  the chosen log-prob so it does not collapse.
- Track the share of pairs whose reward margin is still below 1 as the
  "informative pair" ratio.

## Serving benchmark (A100, 100 held-out prompts, warmup excluded)

| Backend | Concurrency | Output tok/s | TTFT P50 (ms) | TPOT P50 (ms) | E2E P95 (ms) | Format pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HF native | 1 | 33.4 | 35 | 29.95 | 8,189 | 97% |
| vLLM BF16 | 1 | 98.3 | 25 | 10.08 | 2,759 | 97% |
| vLLM W8A8 INT8 | 1 | 139.0 | 20 | 7.12 | 1,949 | 94% |
| vLLM BF16 | 16 | 1,359.5 | 40 | 10.69 | 2,957 | 97% |
| vLLM W8A8 INT8 | 16 | 1,915.4 | 33 | 7.55 | 2,073 | 96% |

At a single request, vLLM BF16 gives **2.95x** HF throughput with 66% lower P95
latency. W8A8 INT8 adds another **1.41x** over BF16 at every concurrency level and
cuts P95 latency by about 29%. Format pass rate drops 1–3 points under INT8.
All vLLM runs meet the 3 s P95 SLA at 16 concurrent requests.

The HF baseline is a single generation worker, so its numbers at concurrency
above 1 mostly measure queueing (for example 40.8x at 16). The concurrency-1 row
is the fair per-request comparison. HF batching was not benchmarked.

Raw reports and adapters are stored outside Git in the configured storage
directory under `artifacts/phase7_gpu_results/`.
