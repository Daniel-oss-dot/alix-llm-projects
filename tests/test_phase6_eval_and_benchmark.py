"""Offline acceptance checks for Phase 6 evaluation, serving, and Colab."""

import ast
import asyncio
import json
import os
import re
import subprocess
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from projects.feedback_finetune.benchmark import (
    benchmark_hf_native,
    benchmark_openai_streaming_endpoint,
    build_vllm_serve_command,
    compare_serving_runs,
    write_benchmark_reports,
)
from projects.feedback_finetune.data import build_feedback_dataset
from projects.feedback_finetune.data.models import FeedbackTaskType
from projects.feedback_finetune.evaluation import (
    BlindPairPublic,
    BlindVoteRecord,
    GenerationOutputRecord,
    PositionSwappedLLMJudge,
    compare_model_formats,
    create_double_blind_pack,
    evaluate_format_compliance,
    generate_predictions_via_api_or_local,
    score_blind_votes,
)
from projects.feedback_finetune.evaluation.blind_eval import wilson_ci_95
from projects.feedback_finetune.evaluation.format_eval import read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def held_out():
    return build_feedback_dataset(sft_total=20, dpo_total=0, eval_total=20).eval_test


def prediction(record, tag, response):
    return GenerationOutputRecord(
        sample_id=record.sample_id,
        model_tag=tag,
        task_type=record.task_type,
        cefr_level=record.target_cefr,
        response=response,
    )


def sample_outputs(records):
    return {
        tag: [
            prediction(record, tag, record.reference_feedback if i < valid else "Incomplete")
            for i, record in enumerate(records)
        ]
        for tag, valid in (("base", 12), ("sft", 19), ("dpo", 19))
    }


def test_format_scores_and_comparison(held_out):
    outputs = sample_outputs(held_out)
    reports = {
        tag: evaluate_format_compliance(rows[::-1], held_out) for tag, rows in outputs.items()
    }
    assert [reports[tag].pass_rate for tag in outputs] == [0.60, 0.95, 0.95]
    assert reports["base"].violation_counts["missing_slots"] == 8
    assert reports["base"].violation_counts["invalid_cefr_badge"] == 8
    assert reports["base"].mean_subcheck_score < reports["sft"].mean_subcheck_score
    assert set(reports["sft"].by_task_pass_rate) == set(FeedbackTaskType)
    assert set(reports["sft"].by_cefr_pass_rate) == {row.target_cefr for row in held_out}
    markdown = compare_model_formats(reports)
    assert "`sft_vs_base_delta` +35.00 pp" in markdown
    assert "`dpo_vs_sft_delta` +0.00 pp" in markdown
    assert "Violation counts" in markdown


@pytest.mark.parametrize("problem", ["missing", "duplicate", "extra", "mixed"])
def test_format_rejects_invalid_coverage(held_out, problem):
    outputs = sample_outputs(held_out)["base"]
    if problem == "missing":
        outputs.pop()
    elif problem == "duplicate":
        outputs[-1] = outputs[0]
    elif problem == "extra":
        outputs[-1] = outputs[-1].model_copy(update={"sample_id": "unseen-sample"})
    else:
        outputs[-1] = outputs[-1].model_copy(update={"model_tag": "unrelated"})
    with pytest.raises(ValueError):
        evaluate_format_compliance(outputs, held_out)


def test_local_prediction_batches_and_exports(held_out, tmp_path):
    generator = Mock()
    generator.generate.side_effect = [["First", "Second"], ["Third"]]
    generator.tokenizer.encode.return_value = [1, 2]
    results = generate_predictions_via_api_or_local(
        held_out[:3],
        "base",
        tmp_path,
        generator=generator,
        batch_size=2,
        max_tokens=8,
    )
    assert [row.response for row in results] == ["First", "Second", "Third"]
    assert [row.output_tokens for row in results] == [2, 2, 2]
    assert [len(call.args[0]) for call in generator.generate.call_args_list] == [2, 1]
    assert generator.generate.call_args.kwargs == {"max_new_tokens": 8}
    assert read_jsonl(tmp_path / "base_outputs.jsonl", GenerationOutputRecord) == results


def test_endpoint_predictions_preserve_usage_and_chat(held_out, tmp_path, monkeypatch):
    from projects.feedback_finetune.evaluation import format_eval

    def respond(request):
        payload = json.loads(request.content)
        assert payload["messages"] == [msg.model_dump() for msg in held_out[0].prompt]
        assert payload["model"] == "remote-model"
        assert payload["temperature"] == 0
        return httpx.Response(
            200,
            json={
                "id": "mock",
                "model": "remote-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "feedback"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
            },
        )

    real_client = format_eval.OpenAI
    monkeypatch.setattr(
        format_eval,
        "OpenAI",
        lambda **kwargs: real_client(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond))
        ),
    )
    results = generate_predictions_via_api_or_local(
        held_out[:1],
        "base",
        tmp_path,
        base_url="https://mock.invalid/v1",
        model="remote-model",
    )
    assert results[0].response == "feedback"
    assert results[0].output_tokens == 2
    assert read_jsonl(tmp_path / "base_outputs.jsonl", GenerationOutputRecord) == results


def test_blind_pack_public_html_and_accurate_key(held_out, tmp_path):
    records = [
        held_out[i % len(held_out)].model_copy(update={"sample_id": f"sample-{i:03d}"})
        for i in range(100)
    ]
    left = [prediction(row, "sft", f"Left feedback {i}") for i, row in enumerate(records)]
    right = [prediction(row, "dpo", f"Right feedback {i}") for i, row in enumerate(records)]
    injection = "</script><img src=x onerror=alert(1)>"
    left[0].response += f" sFt {injection}"
    records[0] = records[0].model_copy(deep=True)
    records[0].prompt[-1] = records[0].prompt[-1].model_copy(update={"content": "DPO example"})
    public, secret, ui = create_double_blind_pack(left, right[::-1], records, tmp_path)
    pairs = read_jsonl(public, BlindPairPublic)
    key = json.loads(secret.read_text(encoding="utf-8"))
    page = ui.read_text(encoding="utf-8")
    assert len(pairs) == len(key) == 100
    for path in (public, ui):
        content = path.read_text(encoding="utf-8").casefold()
        assert "sft" not in content and "dpo" not in content
    assert injection not in page
    assert "\\u003c/script>" in page
    assert all(
        word in page
        for word in (
            "localStorage",
            "keydown",
            "download",
            "votes.jsonl",
            "候选回复 A",
            "候选回复 B",
        )
    )
    assert set(json.loads(public.read_text(encoding="utf-8").splitlines()[0])) == {
        "blind_id",
        "sample_id",
        "task_type",
        "cefr_level",
        "user_prompt",
        "option_a",
        "option_b",
    }
    assert 40 <= Counter(value["A"] for value in key.values())["dpo"] <= 60
    for i, pair in enumerate(pairs):
        assignment = key[pair.blind_id]
        assert pair.blind_id == f"BLIND-{i + 1:03d}"
        assert pair.sample_id == assignment["sample_id"] == records[i].sample_id
        by_label = {assignment["A"]: pair.option_a, assignment["B"]: pair.option_b}
        assert by_label["sft"] == (
            left[i].response.replace("sFt", "[redacted]") if i == 0 else left[i].response
        )
        assert by_label["dpo"] == right[i].response
    other, _, _ = create_double_blind_pack(left, right, records, tmp_path / "same-seed")
    assert other.read_bytes() == public.read_bytes()


def test_preference_scoring_with_ties_and_wilson_interval(held_out, tmp_path):
    records = [
        held_out[i % len(held_out)].model_copy(update={"sample_id": f"sample-{i}"})
        for i in range(55)
    ]
    outputs = sample_outputs(records)
    public, key_file, _ = create_double_blind_pack(
        outputs["sft"], outputs["dpo"], records, tmp_path
    )
    key = json.loads(key_file.read_text(encoding="utf-8"))
    votes = []
    for i, row in enumerate(read_jsonl(public, BlindPairPublic)):
        model = "dpo" if i < 36 else "sft"
        vote = "A" if key[row.blind_id]["A"] == model else "B"
        votes.append(
            BlindVoteRecord(
                blind_id=row.blind_id, winner=vote if i < 50 else "tie", task_type=row.task_type
            )
        )
    report = score_blind_votes(votes, key)
    assert (report.dpo_wins, report.sft_wins, report.ties) == (36, 14, 5)
    assert report.dpo_win_rate_excl_ties == 0.72
    assert report.dpo_preference_score == (36 + 2.5) / 55
    assert report.wilson_ci_95 == pytest.approx((0.583348763, 0.825258293))
    assert 0 < report.wilson_ci_95[0] < 0.72 < report.wilson_ci_95[1] < 1
    assert report.position_a_win_rate == sum(vote.winner == "A" for vote in votes) / 50
    assert sum(task.dpo_wins for task in report.by_task.values()) == 36
    assert wilson_ci_95(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError, match="Duplicate vote"):
        score_blind_votes([votes[0], votes[0]], key)
    with pytest.raises(ValueError, match="missing assignment"):
        score_blind_votes(votes, {})


@pytest.mark.parametrize(
    ("picks", "winner", "consistent", "same_position"),
    [
        (("A", "B"), "A", True, 0),
        (("B", "A"), "B", True, 0),
        (("A", "A"), "tie", False, 1),
        (("tie", "tie"), "tie", False, 0),
        (("A", "tie"), "tie", False, 0),
    ],
)
def test_position_swapped_judge(held_out, picks, winner, consistent, same_position):
    router = Mock()
    router.chat_completion.side_effect = picks
    row = held_out[0]
    pair = BlindPairPublic(
        blind_id="BLIND-001",
        sample_id=row.sample_id,
        task_type=row.task_type,
        cefr_level=row.target_cefr,
        user_prompt="Learner prompt",
        option_a="Candidate one",
        option_b="Candidate two",
    )
    vote = PositionSwappedLLMJudge(router).judge_pair(pair)
    assert vote.winner == winner
    assert vote.position_consistent is consistent
    orientations = []
    for call in router.chat_completion.call_args_list:
        assert call.args[0].value == "deepseek"
        assert call.kwargs["model"] == "deepseek-chat"
        assert call.kwargs["temperature"] == 0.0
        user = json.loads(call.args[1][1]["content"])
        orientations.append((user["A"], user["B"]))
    assert orientations == [("Candidate one", "Candidate two"), ("Candidate two", "Candidate one")]
    report = score_blind_votes([vote], {pair.blind_id: {"A": "sft", "B": "dpo"}})
    assert report.same_position_disagreements == same_position
    assert report.position_inconsistent == int(not consistent)


def _delta(text):
    return {"choices": [{"delta": {"content": text}}]}


def _event(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


class ClockedSSE(httpx.AsyncByteStream):
    def __init__(self, frames, advance):
        self.frames = frames
        self.advance = advance

    async def __aiter__(self):
        for interval, frame in self.frames:
            self.advance(interval)
            yield frame


@pytest.mark.asyncio
async def test_streaming_metrics_warmup_excluded(held_out, tmp_path):
    now = 0.0
    calls = 0
    sample = held_out[0]

    def advance(seconds):
        nonlocal now
        now += seconds

    def handler(request):
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
        warmup = calls == 1
        answer = "Unusable" if warmup else sample.reference_feedback
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=ClockedSSE(
                [
                    (0.01, _event({"choices": [{"delta": {"role": "assistant"}}]})),
                    (0.09 if not warmup else 9.99, _event(_delta(answer[:30]))),
                    (0.10, _event(_delta(answer[30:]))),
                    (
                        0.09,
                        _event(
                            {"choices": [], "usage": {"completion_tokens": 999 if warmup else 11}}
                        ),
                    ),
                    (0.01, b"data: [DONE]\n\n"),
                ],
                advance,
            ),
        )

    summary = await benchmark_openai_streaming_endpoint(
        [sample, sample],
        base_url="https://mock.invalid/v1/",
        model="remote-model",
        warmup_requests=1,
        transport=httpx.MockTransport(handler),
        clock=lambda: now,
    )
    assert calls == 3 and summary.num_requests == 2
    assert summary.wall_time_s == pytest.approx(0.6)
    assert summary.ttft_p50_ms == pytest.approx(100)
    assert summary.ttft_p95_ms == pytest.approx(100)
    assert summary.tpot_p50_ms == pytest.approx(20)
    assert summary.e2e_p50_ms == pytest.approx(300)
    assert summary.e2e_p95_ms == pytest.approx(300)
    assert summary.output_tokens_per_sec == pytest.approx(22 / 0.6)
    assert summary.requests_per_sec == pytest.approx(2 / 0.6)
    assert summary.format_pass_rate_under_load == 1.0
    baseline = summary.model_copy(
        update={
            "backend_label": "HF native",
            "output_tokens_per_sec": summary.output_tokens_per_sec / 3,
            "e2e_p95_ms": 600,
            "format_pass_rate": 0.95,
        }
    )
    report = compare_serving_runs(baseline, summary, sla_p95_ms=350)
    assert report.throughput_speedup == pytest.approx(3)
    assert report.p95_latency_reduction_pct == pytest.approx(50)
    assert report.format_retention_delta == pytest.approx(0.05)
    assert report.sla_passed
    markdown, machine = write_benchmark_reports(tmp_path, [baseline, summary], [report])
    assert "3.00" in markdown.read_text(encoding="utf-8")
    assert json.loads(machine.read_text(encoding="utf-8"))["runs"][1]["num_requests"] == 2


@pytest.mark.asyncio
async def test_stream_concurrency_and_token_fallback(held_out):
    active = peak = 0
    started = asyncio.Event()
    response_body = _event(_delta("Hello你好 world")) + b"data: [DONE]\n\n"

    async def respond(_request):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 2:
            started.set()
        await asyncio.wait_for(started.wait(), 2)
        active -= 1
        return httpx.Response(200, content=response_body)

    opts = {
        "base_url": "https://mock.invalid/v1",
        "model": "test",
        "concurrency": 2,
        "transport": httpx.MockTransport(respond),
        "warmup_requests": 0,
        "validate_format": False,
    }
    runs = await benchmark_openai_streaming_endpoint(held_out[:3], **opts)
    assert peak == 2
    assert runs.format_pass_rate is None
    assert runs.output_tokens_per_sec * runs.wall_time_s == pytest.approx(12)
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2, 3]
    runs = await benchmark_openai_streaming_endpoint(held_out[:3], tokenizer=tokenizer, **opts)
    assert runs.output_tokens_per_sec * runs.wall_time_s == pytest.approx(9)
    tokenizer.encode.assert_called_with("Hello你好 world", add_special_tokens=False)


@pytest.mark.asyncio
async def test_stream_requires_terminal_frame(held_out):
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, content=_event(_delta("partial")))
    )
    with pytest.raises(ExceptionGroup) as error:
        await benchmark_openai_streaming_endpoint(
            held_out[:1],
            base_url="https://mock.invalid/v1",
            model="test",
            warmup_requests=0,
            transport=transport,
        )
    assert "missing [DONE]" in str(error.value.exceptions[0])


@pytest.mark.asyncio
async def test_native_hf_runner_cpu_smoke(held_out, tmp_path, monkeypatch):
    import torch

    from projects.feedback_finetune.training.inference import FeedbackGenerator
    from projects.feedback_finetune.training.tokenization import create_tiny_qwen2_checkpoint

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = create_tiny_qwen2_checkpoint(tmp_path / "checkpoint")
        generator = FeedbackGenerator(checkpoint, device="cpu")
        report = await benchmark_hf_native(
            held_out[:2],
            generator=generator,
            concurrency=2,
            warmup_requests=1,
            max_tokens=3,
        )
    finally:
        torch.set_num_threads(threads)
    assert report.num_requests == 2
    assert report.output_tokens_per_sec * report.wall_time_s >= 2
    assert report.ttft_p50_ms is not None
    assert report.e2e_p95_ms >= report.ttft_p50_ms
    assert report.format_pass_rate == 0.0


def test_vllm_command_preserves_checkpoint_as_single_argument():
    model = Path("checkpoints/model with spaces")
    bf16 = build_vllm_serve_command(model)
    assert bf16[:3] == ["vllm", "serve", str(model)]
    assert bf16[bf16.index("--dtype") + 1] == "bfloat16"
    assert bf16[bf16.index("--max-model-len") + 1] == "2048"
    assert bf16[bf16.index("--gpu-memory-utilization") + 1] == "0.9"
    assert "--enable-prefix-caching" in bf16
    int8 = build_vllm_serve_command(model, precision="int8")
    assert int8[int8.index("--quantization") + 1] == "compressed-tensors"
    bnb = build_vllm_serve_command(
        model, precision="int8", quantization="bitsandbytes", fp8_kv_cache=True
    )
    assert bnb[bnb.index("--load-format") + 1] == "bitsandbytes"
    assert bnb[bnb.index("--kv-cache-dtype") + 1] == "fp8"


def test_colab_nbformat_and_pure_python_cells():
    path = ROOT / "notebooks/alix_phase7_colab_gpu_runner.ipynb"
    raw = path.read_text(encoding="utf-8")
    notebook = json.loads(raw)
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    codes = []
    for cell in notebook["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cell["id"])
        assert isinstance(cell["metadata"], dict)
        assert isinstance(cell["source"], list) and all(isinstance(s, str) for s in cell["source"])
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            tree = ast.parse(source, filename=f"{path.name}:{cell['id']}")
            for node in ast.walk(tree):
                if isinstance(node, ast.List):
                    for flag, script in pairwise(node.elts):
                        if isinstance(flag, ast.Constant) and flag.value == "-c":
                            ast.parse(ast.literal_eval(script), filename=f"{cell['id']} subprocess")
            codes.append(source)
    assert len(codes) == 8
    assert "AUTO_UNASSIGN_GPU = True" in codes[0]
    assert "if AUTO_UNASSIGN_GPU:" in codes[-1] and "runtime.unassign()" in codes[-1]
    assert "phase7_results_bundle.tar.gz" in codes[-1]
    assert not any("/" + prefix + "/" in raw for prefix in ("Volumes", "Users", "home"))


def _cli(tmp_path, name, *args, bootstrap=None):
    script = ROOT / "scripts" / name
    prefix = [sys.executable, "-c", bootstrap] if bootstrap else [sys.executable]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    result = subprocess.run(
        [*prefix, str(script), *map(str, args)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result


def test_feedback_eval_cli_roundtrip(held_out, tmp_path):
    eval_file = write_jsonl(tmp_path / "held-out.jsonl", held_out)
    for tag, rows in sample_outputs(held_out).items():
        write_jsonl(tmp_path / "predictions" / f"{tag}_outputs.jsonl", rows)
    output = tmp_path / "review"
    _cli(
        tmp_path,
        "run_feedback_eval.py",
        "run",
        "--eval-jsonl",
        eval_file,
        "--predictions-dir",
        tmp_path / "predictions",
        "--output-dir",
        output,
    )
    reports = json.loads((output / "format_eval_report.json").read_text(encoding="utf-8"))
    assert reports["base"]["pass_rate"] == 0.6
    key_file = output / "blind_key_secret.json"
    sheet_file = output / "blind_sheet_public.jsonl"
    votes = write_jsonl(
        tmp_path / "votes.jsonl", [BlindVoteRecord(blind_id="BLIND-001", winner="A")]
    )
    _cli(
        tmp_path,
        "run_feedback_eval.py",
        "score",
        "--votes",
        votes,
        "--blind-key",
        key_file,
        "--blind-sheet",
        sheet_file,
        "--output-dir",
        output,
    )
    prefs = json.loads((output / "human_preference_report.json").read_text(encoding="utf-8"))
    assert prefs["total_votes"] == 1
    assert len(prefs["by_task"]) == 1


def test_benchmark_cli_writes_same_load_int8_comparison(held_out, tmp_path):
    eval_file = write_jsonl(tmp_path / "held-out.jsonl", held_out[:2])
    output = tmp_path / "benchmark"
    bootstrap = """
import json, runpy, sys
import httpx

def respond(request):
    body = json.loads(request.content)
    assert body["stream"] and request.url.host in {"bf16.invalid", "int8.invalid"}
    frames = [
        {"choices": [{"delta": {"content": "Feedback"}}]},
        {"choices": [], "usage": {"completion_tokens": 1}},
    ]
    stream = "".join(f"data: {json.dumps(frame)}\\n\\n" for frame in frames)
    return httpx.Response(200, text=stream + "data: [DONE]\\n\\n")

class MockClient(httpx.AsyncClient):
    def __init__(self, **kwargs):
        kwargs["transport"] = httpx.MockTransport(respond)
        super().__init__(**kwargs)

httpx.AsyncClient = MockClient
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    _cli(
        tmp_path,
        "run_vllm_benchmark.py",
        "--eval-jsonl",
        eval_file,
        "--output-dir",
        output,
        "--vllm-url",
        "https://bf16.invalid/v1",
        "--int8-url",
        "https://int8.invalid/v1",
        "--skip-hf",
        "--concurrency",
        1,
        2,
        "--warmup-requests",
        1,
        bootstrap=bootstrap,
    )
    report = json.loads((output / "vllm_benchmark_report.json").read_text(encoding="utf-8"))
    assert report["configuration"]["warmup_requests_per_run"] == 1
    assert len(report["runs"]) == 4 and len(report["comparisons"]) == 2
    assert all(row["num_requests"] == 2 and row["format_pass_rate"] == 0 for row in report["runs"])
    assert report["comparisons"][1]["baseline"]["backend_label"] == "vLLM BF16"
    assert report["comparisons"][1]["candidate"]["backend_label"] == "vLLM INT8"
    assert report["comparisons"][1]["format_retention_delta"] == 0


def test_wandb_offline_mode_needs_no_api_key(monkeypatch):
    from projects.feedback_finetune.training.config import SFTExperimentConfig, resolve_runtime_env

    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("WANDB_MODE", "offline")
    config = SFTExperimentConfig(
        run_name="offline-tracking", device="cpu", use_wandb=True, quantization={"use_4bit": False}
    )
    assert resolve_runtime_env(config).report_to == ["wandb"]
    assert resolve_runtime_env(config.model_copy(update={"use_wandb": False})).report_to == "none"


def test_int8_export_calibrates_chat_and_writes_standalone_files(held_out, tmp_path, monkeypatch):
    from types import ModuleType

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from projects.feedback_finetune.benchmark import export_w8a8_int8_for_vllm
    from projects.feedback_finetune.data.models import Message, SFTRecord

    record = held_out[0]
    training_record = SFTRecord(
        **record.model_dump(exclude={"prompt", "reference_feedback", "target_cefr"}),
        messages=[*record.prompt, Message(role="assistant", content=record.reference_feedback)],
    )
    mock_quantizer = Mock()
    mock_smoothquant = Mock(return_value="smooth")
    mock_gptq = Mock(return_value="weight-and-activation-int8")
    for name, symbol, mock in (
        ("llmcompressor", "oneshot", mock_quantizer),
        ("llmcompressor.modifiers.gptq", "GPTQModifier", mock_gptq),
        ("llmcompressor.modifiers.transform.smoothquant", "SmoothQuantModifier", mock_smoothquant),
    ):
        module = ModuleType(name)
        setattr(module, symbol, mock)
        monkeypatch.setitem(sys.modules, name, module)

    tokenizer = Mock(return_value={"input_ids": [1, 2], "attention_mask": [1, 1]})
    tokenizer.apply_chat_template.return_value = "formatted training chat"
    weights = Mock()

    def save_weights(path, **_kwargs):
        path.mkdir()
        (path / "config.json").write_text("{}", encoding="utf-8")

    weights.save_pretrained.side_effect = save_weights
    tokenizer.save_pretrained.side_effect = lambda path: (path / "tokenizer.json").touch()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", Mock(return_value=tokenizer))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", Mock(return_value=weights))

    target = export_w8a8_int8_for_vllm(
        "local-checkpoint",
        [training_record],
        tmp_path / "int8",
        num_calibration_samples=5,
    )
    kwargs = mock_quantizer.call_args.kwargs
    assert kwargs["dataset"][0]["input_ids"] == [1, 2]
    assert kwargs["num_calibration_samples"] == 1
    assert kwargs["recipe"] == ["smooth", "weight-and-activation-int8"]
    mock_smoothquant.assert_called_once_with(smoothing_strength=0.8)
    mock_gptq.assert_called_once_with(targets="Linear", scheme="W8A8", ignore=["lm_head"])
    weights.save_pretrained.assert_called_once()
    assert weights.save_pretrained.call_args.kwargs["save_compressed"] is True
    assert {p.name for p in target.iterdir()} == {"config.json", "tokenizer.json"}


def test_colab_archive_is_verified_before_unassign(tmp_path, monkeypatch):
    import tarfile
    from types import ModuleType

    source = ROOT / "notebooks/alix_phase7_colab_gpu_runner.ipynb"
    notebook = json.loads(source.read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "bundle-and-release")
    run = tmp_path / "runs" / "test"
    required = [
        "gpu.json",
        "gpu_dependencies.txt",
        "datasets/funnel_report.json",
        "datasets/funnel_report.md",
        "training/sft/sft_metrics.json",
        "training/sft/adapter/adapter_model.safetensors",
        "training/dpo/dpo_metrics.json",
        "training/dpo/adapter/adapter_model.safetensors",
        "training/ablation/sweep/sft_metrics.json",
        "training/ablation/sweep/adapter/adapter_model.safetensors",
        "evaluation/format_eval_report.md",
        "evaluation/format_eval_report.json",
        "evaluation/blind_review_ui.html",
        "evaluation/blind_sheet_public.jsonl",
        "evaluation/blind_key_secret.json",
        "benchmark/vllm_benchmark_report.md",
        "benchmark/vllm_benchmark_report.json",
    ]
    for name in required:
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    bundle = tmp_path / "phase7_results_bundle.tar.gz"

    def verify():
        with tarfile.open(bundle, "r:gz") as archive:
            assert set(archive.getnames()) == set(required)
            assert archive.extractfile("evaluation/blind_review_ui.html").read().decode() == (
                "evaluation/blind_review_ui.html"
            )

    colab = ModuleType("google.colab")
    colab.runtime = Mock()
    colab.runtime.unassign.side_effect = verify
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    variables = {
        "Path": Path,
        "RUN_DIR": run,
        "DRIVE_ROOT": tmp_path,
        "DATA": run / "datasets",
        "SFT_RUN": run / "training/sft",
        "DPO_RUN": run / "training/dpo",
        "SFT_ADAPTER": run / "training/sft/adapter",
        "DPO_ADAPTER": run / "training/dpo/adapter",
        "SWEEP_ROOT": run / "training/ablation",
        "EVAL_DIR": run / "evaluation",
        "BENCH_DIR": run / "benchmark",
        "RUN_CONFIGS": run / "configs",
        "ABLATIONS": ("sweep",),
        "RUN_DEEPSEEK_JUDGE": False,
        "AUTO_UNASSIGN_GPU": True,
    }
    release = compile("".join(cell["source"]), source.name, "exec")
    exec(release, variables)  # noqa: S102 - trusted notebook cell with a mocked runtime
    colab.runtime.unassign.assert_called_once()
    colab.runtime.unassign.reset_mock()
    variables["AUTO_UNASSIGN_GPU"] = False
    exec(release, variables)  # noqa: S102 - trusted notebook cell with a mocked runtime
    colab.runtime.unassign.assert_not_called()
