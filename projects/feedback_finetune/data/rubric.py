"""Compact ChatML instruction and validation for the three bilingual task rubrics."""

import re

from pydantic import BaseModel, Field

from .models import CEFRLevel, FeedbackTaskType

COMPACT_SYSTEM_PROMPT = (
    "You are Alix, a supportive English tutor for Chinese-speaking learners. Read the task and "
    "learner CEFR in the user header and include the matching [CEFR: level] badge. Use five "
    "ordered bilingual Markdown sections. For essay_feedback give an overall assessment, key "
    "issues, reasons, a polished rewrite, and a drill. For spoken_correction diagnose, contrast "
    "the error and fix, explain grammar and pragmatics, offer two natural versions, and give "
    "a shadowing drill. For grammar_explanation state the rule, contrast examples, explain "
    "usage and pitfalls, give a spoken pattern, and end with a quick check. Quote the learner's "
    "words accurately, explain why in Chinese, and keep English examples appropriate to their level."
)

RUBRIC_HEADINGS = {
    FeedbackTaskType.ESSAY_FEEDBACK: (
        "整体诊断 Overall Assessment",
        "核心问题定位 Key Issues",
        "规则与原因解析 Why It Matters",
        "高分地道改写 Polished Rewrite",
        "下一步微练习 Next-Step Drill",
    ),
    FeedbackTaskType.SPOKEN_CORRECTION: (
        "口语诊断 Spoken Diagnosis",
        "纠错对比 Error -> Fix",
        "母语思维与语法点拨 Grammar & Pragmatics Note",
        "地道口语双版本 Natural Upgrades",
        "跟读造句微练习 Shadowing Drill",
    ),
    FeedbackTaskType.GRAMMAR_EXPLANATION: (
        "核心结论 Core Rule",
        "正误对比 Contrast Examples",
        "语境与易混辨析 Usage & Pitfalls",
        "口语高频句型 Spoken Pattern",
        "即时自测 Quick Check",
    ),
}

BADGE = re.compile(r"\[CEFR: ([ABC][12])\]")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+.*$", re.MULTILINE)
CJK = re.compile(r"[\u3400-\u9fff]")
ENGLISH = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b", re.ASCII)
PLACEHOLDER = re.compile(
    r"\bTODO\b|\[\s*(?:insert|placeholder|your (?:text|answer))\b|"
    r"^\s*(?:[-*]\s*)?(?:\.{3,}|…+|TBD|N/A)\s*$|"
    r"\b(?:as an AI|I (?:cannot|can't|am unable to) (?:help|provide|assist|comply|evaluate))\b|"
    r"作为(?:一名|一个)?AI|无法(?:提供|完成|协助)这项",
    re.IGNORECASE | re.MULTILINE,
)


class FormatCheckResult(BaseModel):
    passed: bool
    score: float = Field(ge=0, le=1)
    missing_slots: list[str]
    violations: list[str]


def rubric_headings(task_type: FeedbackTaskType) -> tuple[str, ...]:
    return tuple(f"### 【{name}】" for name in RUBRIC_HEADINGS[task_type])


def _plain(text: str) -> str:
    return text.strip(" \t\n`*_-→:：‘’“”\"'")


def _concrete_pair(before: str, after: str) -> bool:
    left, right = _plain(before), _plain(after)
    return bool(
        ENGLISH.search(left) and ENGLISH.search(right) and left.casefold() != right.casefold()
    )


def validate_feedback_format(
    text: str, task_type: FeedbackTaskType, target_cefr: CEFRLevel | None = None
) -> FormatCheckResult:
    expected = rubric_headings(task_type)
    headings = list(HEADING.finditer(text))
    sections = {
        heading.group().rstrip(): text[heading.end() : end].strip()
        for heading, end in zip(headings, [h.start() for h in headings[1:]] + [len(text)])
    }
    missing = [name for name in expected if not sections.get(name)]
    badges = BADGE.findall(text)
    body = "\n".join(BADGE.sub("", value) for value in sections.values())
    comparison = sections.get(expected[1], "")
    if task_type == FeedbackTaskType.GRAMMAR_EXPLANATION:
        pair = re.search(r"❌([^✅]+)✅([^\n]+)", comparison)
        concrete = pair is not None and _concrete_pair(*pair.groups())
    else:
        concrete = any(
            _concrete_pair(*line.split("->", 1)) for line in comparison.splitlines() if "->" in line
        )
    checks = {
        "missing_slots": not missing,
        "heading_order_or_extra_heading": tuple(h.group().rstrip() for h in headings) == expected,
        "short_section": all(len(sections.get(name, "")) >= 20 for name in expected),
        "invalid_cefr_badge": len(badges) == 1
        and (target_cefr is None or badges[0] == target_cefr),
        "missing_concrete_error_fix": concrete,
        "insufficient_chinese": len(CJK.findall(body)) >= 30,
        "insufficient_english": len(ENGLISH.findall(body)) >= 8,
        "placeholder_or_refusal": not PLACEHOLDER.search(text),
        "length_out_of_bounds": 220 <= len(text) <= 2200,
    }
    violations = [name for name, passed in checks.items() if not passed]
    return FormatCheckResult(
        passed=not violations,
        score=(len(checks) - len(violations)) / len(checks),
        missing_slots=missing,
        violations=violations,
    )
