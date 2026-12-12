"""Phase 4 acceptance tests with authored fixtures and mocked Hugging Face streams."""

import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import pytest

from alix_common.llm_client import LLMProvider
from projects.feedback_finetune.data import (
    CEFRLevel,
    DPORecord,
    EvalTestRecord,
    FeedbackTaskType,
    SFTRecord,
    audit_dataset_leakage,
    build_feedback_dataset,
    validate_feedback_format,
    write_previews,
)
from projects.feedback_finetune.data.deduplication import (
    NearDuplicateIndex,
    jaccard_similarity,
    normalize_for_dedup,
    normalized_hash,
    shingles,
)
from projects.feedback_finetune.data.rubric import COMPACT_SYSTEM_PROMPT, rubric_headings
from projects.feedback_finetune.data.sources import (
    COEDIT,
    GRAMMAR_SCENARIOS,
    IELTS,
    IELTS_FALLBACK,
    band_to_cefr,
    build_offline_fixtures,
    iter_coedit,
    iter_ielts,
    load_hf_records,
    strip_coedit_instruction,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset():
    return build_feedback_dataset(sft_total=200, dpo_total=60, eval_total=30)


@pytest.mark.parametrize("task", list(FeedbackTaskType))
def test_rubric_acceptance_and_failures(dataset, task):
    record = next(r for r in dataset.sft_train if r.task_type == task)
    text = record.messages[-1].content
    assert validate_feedback_format(text, task, record.cefr_level).score == 1
    first, second, *_, last = rubric_headings(task)
    unordered = text.replace(first, "<first>").replace(second, first).replace("<first>", second)
    comparison_removed = (
        text.replace("❌", "").replace("✅", "")
        if task == FeedbackTaskType.GRAMMAR_EXPLANATION
        else text.replace("` -> `", "` / `")
    )
    for changed, violation in (
        (unordered, "heading_order_or_extra_heading"),
        (text.split("\n", 1)[1], "invalid_cefr_badge"),
        (text.replace(f"[CEFR: {record.cefr_level.value}]", "[CEFR: Z9]"), "invalid_cefr_badge"),
        (comparison_removed, "missing_concrete_error_fix"),
        (re.sub(r"[\u3400-\u9fff]", "", text), "insufficient_chinese"),
        (text + "\n...", "placeholder_or_refusal"),
        (text + "\nTODO: [insert answer]", "placeholder_or_refusal"),
        (text + "\nAs an AI I cannot provide feedback.", "placeholder_or_refusal"),
        (text.split(last)[0] + last + "\n短句", "short_section"),
        (text + "\n" + "Example " * 350, "length_out_of_bounds"),
    ):
        result = validate_feedback_format(changed, task, record.cefr_level)
        assert not result.passed
        assert 0 <= result.score < 1
        assert violation in result.violations
    assert last in validate_feedback_format(text.split(last)[0], task).missing_slots
    different_level = next(level for level in CEFRLevel if level != record.cefr_level)
    assert not validate_feedback_format(text, task, different_level).passed
    assert 90 <= len(COMPACT_SYSTEM_PROMPT.split()) <= 140


def test_headings_and_badge_do_not_count_towards_english_examples():
    task = FeedbackTaskType.GRAMMAR_EXPLANATION
    sections = [
        f"{heading}\n这是中文讲解与练习请根据这条规律试着完成另外一个例子。"
        for heading in rubric_headings(task)
    ]
    sections[1] += "\n❌ wrong\n✅ right"
    result = validate_feedback_format("[CEFR: A2]\n" + "\n".join(sections), task)
    assert "insufficient_english" in result.violations


def test_dedup_normalization_and_minor_typo():
    assert normalize_for_dedup("  Ｈｅｌｌｏ, world!\nI’m   here. ") == "hello world im here"
    assert normalized_hash("We left, early.") == normalized_hash("  WE LEFT EARLY! ")
    original = (
        "Yesterday after finishing a long meeting at the downtown office my younger sister took "
        "the train to a small village where our friends were waiting to show her the new market "
        "near the station before the evening started"
    )
    typo = original.replace("downtown", "downtwon")
    distinct = "We need directions to the museum before our train leaves the central station."
    index = NearDuplicateIndex()
    assert index.add_if_unique(original)
    assert jaccard_similarity(shingles(original), shingles(typo)) >= 0.82
    assert index.is_near_duplicate(typo)
    assert not index.add_if_unique(typo)
    assert index.add_if_unique(distinct)
    assert shingles("ab") != shingles("cd")


@pytest.mark.parametrize("threshold", [0.65, 0.82, 1])
def test_bucketed_index_agrees_with_exhaustive_search(threshold):
    rng = random.Random(12)
    base = [f"token{index}" for index in range(40)]
    index = NearDuplicateIndex(threshold)
    accepted = []
    for _ in range(80):
        words = base.copy()
        for position in rng.sample(range(len(base)), rng.randrange(9)):
            words[position] = f"change{rng.randrange(5)}"
        text = " ".join(words[: rng.randrange(30, 41)])
        values = shingles(text)
        expected = not any(jaccard_similarity(values, old) >= threshold for old in accepted)
        assert index.add_if_unique(text) == expected
        if expected:
            accepted.append(values)


@pytest.mark.parametrize(
    ("band", "cefr"),
    [
        (3.5, "A2"),
        (5.0, "B1"),
        (5.5, "B1"),
        (6.0, "B2"),
        (6.5, "B2"),
        (7.0, "C1"),
        (7.5, "C1"),
        (8.0, "C2"),
    ],
)
def test_band_mapping(band, cefr):
    assert band_to_cefr(band) == cefr


def test_real_schema_adapters_and_fallback(monkeypatch, tmp_path):
    import datasets

    coedit = [
        {
            "_id": "g",
            "task": "gec",
            "src": "Remove all grammatical errors from this text: "
            "My note says: she walk home after lunch.",
            "tgt": "My note says: she walks home after lunch.",
        },
        {
            "_id": "c",
            "task": "clarity",
            "src": "Rewrite clearly: We have quite a lot of options.",
            "tgt": "We have many options.",
        },
        {
            "_id": "p",
            "task": "paraphrase",
            "src": "Paraphrase this: The weather looks good today.",
            "tgt": "It looks like a fine day.",
        },
        {
            "_id": "x",
            "task": "neutralize",
            "src": "Rewrite: I found it strange.",
            "tgt": "I found it.",
        },
        {"_id": "y", "task": "gec", "src": "Fix this: I am fine.", "tgt": "I am fine!"},
    ]
    primary = {
        "prompt": "Do exams help?",
        "essay": "A learner essay.",
        "evaluation": 'Change "learner essay" to "student essay".',
        "band": "<4",
    }
    fallback = {
        "question": "Should reading take more class time?",
        "essay_text": "A second learner essay.",
        "essay_id": "backup-row",
        "overall_band": 7.5,
        "gpt_advices": ["Expand your reasoning."],
    }
    assert [r.source_id for r in iter_coedit(coedit)] == ["g", "c", "p"]
    assert strip_coedit_instruction(coedit[0]["src"]) == "My note says: she walk home after lunch."
    assert (
        strip_coedit_instruction("My note says: she walk home.") == "My note says: she walk home."
    )
    assert next(iter_ielts([primary])).cefr_level == "A2"
    assert not list(iter_ielts([{**primary, "band": "NaN"}, {**primary, "essay": ""}]))
    calls = []

    def mock_load(name, **kwargs):
        calls.append(name)
        assert kwargs == {"split": "train", "streaming": True, "cache_dir": str(tmp_path)}
        return iter({COEDIT: coedit, IELTS: [primary], IELTS_FALLBACK: [fallback]}[name])

    monkeypatch.setattr(datasets, "load_dataset", mock_load)
    rows = list(load_hf_records(str(tmp_path), per_task=2))
    assert calls == [COEDIT, IELTS, IELTS_FALLBACK]
    assert {r.task_type for r in rows} == set(FeedbackTaskType)
    real = [r for r in rows if r.source_mode == "hf_structured"]
    assert len({r.learner_text for r in real}) == len(real)
    backup = next(r for r in real if r.source_dataset == IELTS_FALLBACK)
    assert (backup.source_id, backup.cefr_level, backup.evaluation) == (
        "backup-row",
        "C1",
        "Expand your reasoning.",
    )
    assert len({scenario.category for scenario in GRAMMAR_SCENARIOS}) == 24
    assert {scenario.cefr for scenario in GRAMMAR_SCENARIOS} == set(CEFRLevel)


def test_pipeline_shapes_rubrics_and_split_ownership(dataset):
    assert tuple(
        map(
            len,
            (
                dataset.sft_train,
                dataset.sft_val,
                dataset.dpo_train,
                dataset.dpo_val,
                dataset.eval_test,
            ),
        )
    ) == (180, 20, 54, 6, 30)
    assert Counter(r.task_type for r in dataset.eval_test) == dict.fromkeys(FeedbackTaskType, 10)
    all_sft = dataset.sft_train + dataset.sft_val
    assert set(Counter(r.task_type for r in all_sft).values()) == {66, 67}
    for record in all_sft:
        system, user, assistant = record.messages
        assert (system.role, user.role, assistant.role) == ("system", "user", "assistant")
        assert user.content.startswith(
            f"[Task: {record.task_type.value} | Learner CEFR: {record.cefr_level.value}]"
        )
        assert validate_feedback_format(
            assistant.content, record.task_type, record.cefr_level
        ).passed
    for split, parents in (
        (dataset.dpo_train, dataset.sft_train),
        (dataset.dpo_val, dataset.sft_val),
    ):
        prompt_to_chosen = {r.messages[1].content: r.messages[-1:] for r in parents}
        for pair in split:
            assert pair.chosen == prompt_to_chosen[pair.prompt[1].content]
            assert validate_feedback_format(
                pair.chosen[0].content, pair.task_type, pair.cefr_level
            ).passed
            assert pair.chosen != pair.rejected
            rejected = validate_feedback_format(
                pair.rejected[0].content,
                pair.task_type,
                pair.cefr_level,
            )
            if pair.rejection_type == "format_slot_drift":
                assert rejected.missing_slots == [rubric_headings(pair.task_type)[-1]]
            else:
                assert rejected.passed
    assert {r.rejection_type for r in dataset.dpo_train} == {
        "blunt_preachy_tone",
        "cefr_level_mismatch",
        "format_slot_drift",
    }
    report = dataset.report
    dropped = sum(value for key, value in report.model_dump().items() if key.startswith("dropped_"))
    assert report.raw_total == dropped + report.unused_clean + 230
    audit = audit_dataset_leakage(
        dataset.sft_train, dataset.sft_val, dataset.eval_test, dataset.dpo_train, dataset.dpo_val
    )
    assert audit.passed and audit.eval_exact_overlap == 0 and audit.max_eval_jaccard < 0.65


def test_leakage_detects_heldout_and_dpo_contamination(dataset):
    first = dataset.sft_train[0]
    leaked = dataset.eval_test[0].model_copy(
        update={"learner_text": first.learner_text, "prompt": first.messages[:-1]}
    )
    audit = audit_dataset_leakage(
        dataset.sft_train, dataset.sft_val, [leaked], dataset.dpo_train, [dataset.dpo_train[0]]
    )
    assert not audit.passed
    assert audit.eval_exact_overlap == 1 and audit.max_eval_jaccard == 1
    assert audit.dpo_wrong_split == 1
    near = first.learner_text + " A different ending."
    assert normalized_hash(near) != normalized_hash(first.learner_text)
    leak = dataset.eval_test[0].model_copy(update={"learner_text": near})
    audit = audit_dataset_leakage([first], [], [leak])
    assert not audit.passed and audit.eval_exact_overlap == 0 and audit.max_eval_jaccard >= 0.65


def test_distillation_calls_router_and_keeps_grounded_fallback():
    real = [
        r.model_copy(update={"source_mode": "hf_structured", "source_dataset": "mock_hf"})
        for r in build_offline_fixtures(100)
    ]
    router = Mock()
    responses = iter((False, True, True))

    def refine(provider, messages, *, model, max_tokens):
        assert provider == LLMProvider.DASHSCOPE and model == "qwen-plus" and max_tokens > 0
        draft = messages[-1]["content"].split("\n\n", 1)[-1]
        if next(responses):
            return draft + "\n读完后用自己的话再说一遍。"
        return "As an AI I cannot help."

    router.chat_completion.side_effect = refine
    built = build_feedback_dataset(
        source="hf",
        records=real,
        sft_total=60,
        dpo_total=20,
        eval_total=12,
        distill_limit=3,
        router=router,
        distill_provider=LLMProvider.DASHSCOPE,
    )
    assert built.report.distill_attempted == 3 and built.report.distill_accepted == 2
    assert sum(r.source_mode == "hf+llm_distilled" for r in built.sft_train + built.sft_val) == 2
    assert all(r.source_mode == "hf_structured" for r in built.eval_test)


def _load_jsonl(path, model):
    return [
        model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]


def test_cli_offline_ignores_dotenv_and_writes_artifacts(tmp_path):
    (tmp_path / ".env").write_text(
        "ALIX_REQUIRE_MOUNTED_VOLUME=true\nALIX_STORAGE_DIR=./wrong\n", encoding="utf-8"
    )
    storage = tmp_path / "results"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/build_feedback_dataset.py"),
            "--source",
            "offline",
            "--sft-total",
            "200",
            "--dpo-total",
            "60",
            "--eval-total",
            "30",
            "--storage-dir",
            str(storage),
        ],
        cwd=tmp_path,
        env={**os.environ, "ALIX_REQUIRE_MOUNTED_VOLUME": "false"},
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    assert "SFT 180/20 | DPO 54/6 | evaluation 30" in result.stdout
    target = storage / "datasets" / "feedback_finetune"
    train = _load_jsonl(target / "sft_train.jsonl", SFTRecord)
    val = _load_jsonl(target / "sft_val.jsonl", SFTRecord)
    test = _load_jsonl(target / "eval_test_100.jsonl", EvalTestRecord)
    dpo_train = _load_jsonl(target / "dpo_train.jsonl", DPORecord)
    dpo_val = _load_jsonl(target / "dpo_val.jsonl", DPORecord)
    assert audit_dataset_leakage(train, val, test, dpo_train, dpo_val).passed
    report = json.loads((target / "funnel_report.json").read_text(encoding="utf-8"))
    assert report["leakage"]["passed"]
    assert report["token_length_percentiles"]["sft_val"]["response"]["p95"] > 0
    assert "## Leakage audit" in (target / "funnel_report.md").read_text(encoding="utf-8")
    assert not (tmp_path / "wrong").exists()


def test_committed_previews_and_writer(dataset, tmp_path):
    write_previews(dataset, tmp_path)
    for directory in (tmp_path, ROOT / "data" / "samples"):
        sft = _load_jsonl(directory / "feedback_sft_preview_15.jsonl", SFTRecord)
        dpo = _load_jsonl(directory / "feedback_dpo_preview_9.jsonl", DPORecord)
        assert Counter(r.task_type for r in sft) == dict.fromkeys(FeedbackTaskType, 5)
        assert Counter(r.task_type for r in dpo) == dict.fromkeys(FeedbackTaskType, 3)
        assert all(r.source_mode == "offline_seed" for r in sft + dpo)
        assert all(
            validate_feedback_format(r.messages[-1].content, r.task_type, r.cefr_level).passed
            for r in sft
        )
        assert all(
            validate_feedback_format(r.chosen[0].content, r.task_type, r.cefr_level).passed
            for r in dpo
        )


def test_hf_pipeline_uses_streaming_rows_for_holdout(monkeypatch):
    import datasets

    coedit, ielts = [], []
    for record in build_offline_fixtures(92):
        if record.task_type == FeedbackTaskType.ESSAY_FEEDBACK:
            ielts.append(
                {
                    "prompt": record.prompt,
                    "essay": record.learner_text,
                    "evaluation": "",
                    "band": {"A1": 4, "A2": 4.5, "B1": 5.5, "B2": 6.5, "C1": 7.5, "C2": 8}[
                        record.cefr_level.value
                    ],
                }
            )
        else:
            coedit.append(
                {
                    "_id": record.source_id,
                    "task": "gec",
                    "tgt": record.target_text,
                    "src": "Update to remove grammar errors: " + record.learner_text,
                }
            )

    def mock_load(name, *, split, streaming, cache_dir):
        assert split == "train" and streaming and cache_dir == "mock-cache"
        return iter({COEDIT: coedit, IELTS: ielts, IELTS_FALLBACK: []}[name])

    monkeypatch.setattr(datasets, "load_dataset", mock_load)
    built = build_feedback_dataset(
        source="hf", sft_total=60, dpo_total=20, eval_total=12, cache_dir="mock-cache"
    )
    assert built.report.leakage["passed"]
    assert {r.source_dataset for r in built.eval_test} == {COEDIT, IELTS}
    assert all(r.source_mode == "hf_structured" for r in built.eval_test)
    assert all(
        "Update to remove grammar errors:" not in r.prompt[1].content for r in built.eval_test
    )
