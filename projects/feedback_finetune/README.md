# Alix English Learning Feedback Fine-tuning

Status: project namespace and shared runtime available; training work is planned.

Planned components:

- Qwen2.5-7B-Instruct LoRA/QLoRA supervised fine-tuning.
- DPO preference optimization and feedback quality evaluation.
- vLLM serving and inference throughput/latency benchmarks.

Use `alix_common` for portable settings, storage, tracing, and provider routing.
Keep datasets, Hugging Face downloads, and experiment outputs on configured storage.
GPU frameworks and training dependencies will be introduced with their implementation;
Phase 0 installs no model weights and starts no inference server.
See the [root setup guide](../../README.md) for development and validation commands.
