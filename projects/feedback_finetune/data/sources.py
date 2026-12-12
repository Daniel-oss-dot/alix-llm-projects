"""Stream corpus rows and make reproducible CEFR practice and offline fixtures."""

import logging
import random
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import islice
from typing import Any

from httpx import HTTPError

from .deduplication import normalize_for_dedup
from .models import CEFRLevel, FeedbackTaskType, RawLearnerRecord

COEDIT = "grammarly/coedit"
IELTS = "chillies/IELTS-writing-task-2-evaluation"
IELTS_FALLBACK = "chillies/ielts-writing-task2-essays"
OFFLINE = "alix_offline_seed"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GrammarScenario:
    category: str
    cefr: CEFRLevel
    error: str
    fix: str
    explanation: str
    drill: str


def _scenario(category, cefr, error, fix, explanation, drill):
    return GrammarScenario(category, CEFRLevel(cefr), error, fix, explanation, drill)


GRAMMAR_SCENARIOS = (
    _scenario(
        "verb_tense",
        "A1",
        "Yesterday I go home early.",
        "Yesterday I went home early.",
        "yesterday 把动作放在已经结束的过去，go 要用不规则过去式 went。",
        "保留 yesterday，把回家换成一次你昨天完成的活动，再读出过去式。",
    ),
    _scenario(
        "subject_verb_agreement",
        "A1",
        "She walk to the library.",
        "She walks to the library.",
        "一般现在时的肯定句里，主语 she 是第三人称单数，walk 加 s。",
        "把主语换成 they，再读两遍，听听动词词尾有没有变化。",
    ),
    _scenario(
        "article",
        "A1",
        "I ate a apple at lunch.",
        "I ate an apple at lunch.",
        "apple 开头是元音音素，可数名词单数前用 an，选择看发音而不是字母。",
        "用 apple 和 banana 各说一句，注意 a 和 an 跟着后面的发音变。",
    ),
    _scenario(
        "preposition",
        "A1",
        "The meeting starts in noon.",
        "The meeting starts at noon.",
        "noon 表示一个具体时点，和 at 搭配；in 常接月份或较长时段。",
        "用 noon 和 July 各说一个安排，同时换掉时间前的介词。",
    ),
    _scenario(
        "countability",
        "A2",
        "She gave me some useful advices.",
        "She gave me some useful advice.",
        "advice 在英语里是不可数名词；说一条建议时可以用 a piece of advice。",
        "分别说出一些建议和一条建议，留意数量放在什么位置。",
    ),
    _scenario(
        "word_order",
        "A2",
        "Where you bought these tickets?",
        "Where did you buy these tickets?",
        "where 提问地点时，把助动词 did 放到主语前，主要动词回到原形 buy。",
        "用相同的疑问句顺序问对方昨天在哪里买了一本书。",
    ),
    _scenario(
        "collocation",
        "A2",
        "We need to do a decision today.",
        "We need to make a decision today.",
        "decision 通常和 make 搭配；把 make a decision 当作一个整体记。",
        "说一个你今天必须做的决定，保留固定搭配并补上决定的内容。",
    ),
    _scenario(
        "modal_usage",
        "A2",
        "You can to visit us tomorrow.",
        "You can visit us tomorrow.",
        "情态动词 can 后直接接动词原形，所以 visit 前不需要 to。",
        "把 visit 换成 call 和 email，分别说完整句，检查动词前的位置。",
    ),
    _scenario(
        "plural_nouns",
        "A2",
        "Three child were waiting outside.",
        "Three children were waiting outside.",
        "three 表示多于一个；child 的复数是不规则形式 children。",
        "先说一个孩子在等，再说三个孩子在等，注意名词和动词都要变。",
    ),
    _scenario(
        "gerund",
        "B1",
        "I avoid to drive downtown at night.",
        "I avoid driving downtown at night.",
        "avoid 后接表示活动的动名词，用 driving 表示尽量避免开车这件事。",
        "用 avoid 加一个以 ing 结尾的活动，说一件你通常尽量避免的事。",
    ),
    _scenario(
        "present_perfect",
        "B1",
        "I live here since 2020.",
        "I have lived here since 2020.",
        "since 引出起点，住在这里的状态延续到现在，用 have lived 把两个时间连起来。",
        "用 since 补上你开始一项爱好的年份，说出这项爱好持续到现在。",
    ),
    _scenario(
        "comparative",
        "B1",
        "The train is more faster than the bus.",
        "The train is faster than the bus.",
        "faster 已经有比较级词尾 er，前面不用再重复加 more。",
        "用 faster 和 more comfortable 分别比较两种交通方式。",
    ),
    _scenario(
        "connector",
        "B1",
        "Although it was late, but we stayed.",
        "Although it was late, we stayed.",
        "although 已经引出让步从句，主句直接接结果，不再重复使用 but。",
        "用 although 说一次遇到困难仍然完成的事，数一数句里有几个转折词。",
    ),
    _scenario(
        "indirect_question",
        "B2",
        "Could you tell me where is the entrance?",
        "Could you tell me where the entrance is?",
        "where 引导的是嵌入问题，从句仍用主语在前、谓语在后的陈述语序。",
        "把车站在哪里改成 Could you tell me 开头的礼貌问路句。",
    ),
    _scenario(
        "relative_clause",
        "B2",
        "This is the book that I bought it yesterday.",
        "This is the book that I bought yesterday.",
        "关系词 that 已经充当 bought 的宾语，从句里不用再添一个 it。",
        "介绍一件你昨天买的东西，用 that 补充信息并检查宾语是否重复。",
    ),
    _scenario(
        "conditional",
        "B2",
        "If I would know the answer, I would tell you.",
        "If I knew the answer, I would tell you.",
        "这里是假设现在知道答案；if 从句用过去式 knew，主句用 would 表示假想结果。",
        "用同一结构说如果你知道路线就会带朋友过去，检查 would 放在哪个分句。",
    ),
    _scenario(
        "passive",
        "B2",
        "The results were publish last week.",
        "The results were published last week.",
        "被动结构用 be 加过去分词，were 负责过去时间，published 表示被发布。",
        "用 were 加过去分词说出另一样上周被公开的信息，再找出动作的承受者。",
    ),
    _scenario(
        "participial_clause",
        "C1",
        "Walking into the room, the lights dazzled me.",
        "Walking into the room, I was dazzled by the lights.",
        "walking 的动作执行者应当是主句主语；把 I 放在主语位置，谁走进房间就清楚了。",
        "用 entering 开头描述你进门后听见的声音，检查进门的人是否是主句主语。",
    ),
    _scenario(
        "inversion",
        "C1",
        "Rarely we see such a clear result.",
        "Rarely do we see such a clear result.",
        "rarely 前置强调低频时，助动词移到主语前；这里用 do 承担倒装。",
        "用 rarely 前置说一件很少发生的事，朗读时检查助动词和主语的位置。",
    ),
    _scenario(
        "parallelism",
        "C1",
        "The course involves reading, writing and to debate.",
        "The course involves reading, writing and debating.",
        "列表里的三项都是 involves 的宾语，统一成 ing 形式可以清楚地标示并列关系。",
        "用三个形式一致的动词描述课程里的活动，再朗读检查第三项是否平行。",
    ),
    _scenario(
        "subjunctive",
        "C1",
        "They insisted that the report is revised promptly.",
        "They insisted that the report be revised promptly.",
        "insist 在这里表示要求采取行动，正式英语可以用原形 be 表达要求，revised 保留被动。",
        "用 recommended that 写一句正式建议，检查从句动词有没有跟着主语变形。",
    ),
    _scenario(
        "mixed_conditional",
        "C2",
        "If I had accepted the post, I would have lived there now.",
        "If I had accepted the post, I would be living there now.",
        "过去没有接受职位是条件，now 把假想结果落在现在，因此用 would be living。",
        "写一个过去决定影响当前生活的假设，让 if 从句和结果分别标出两个时间。",
    ),
    _scenario(
        "modal_perfect",
        "C2",
        "She need not have went to the office.",
        "She need not have gone to the office.",
        "need not have 表示实际发生的动作本无必要，have 后用过去分词 gone。",
        "说一次自己做了后来发现没必要做的事，检查 have 后面的动词形式。",
    ),
    _scenario(
        "correlative_structure",
        "C2",
        "No sooner had we arrived when the gates closed.",
        "No sooner had we arrived than the gates closed.",
        "no sooner 和 than 配对，前置的 no sooner 触发倒装，had 标出先发生的动作。",
        "用 no sooner 和 than 描述两个紧接着发生的动作，并读出两个分句。",
    ),
)

_CONTEXTS = (
    "A neighbor stopped me near the entrance to ask about a missing parcel.",
    "The workshop ran late because the last speaker brought a broken projector.",
    "Our coach set aside ten minutes for conversations before practice.",
    "A friend from my hometown invited several coworkers to dinner.",
    "Everyone in the queue was discussing the handwritten notice on the wall.",
    "We spent most of the journey sharing stories about our first jobs.",
    "During breakfast someone mentioned a message from the local council.",
    "The interviewer wanted an example of a small change with a big effect.",
    "My reading partner asked me to connect the second paragraph to daily life.",
    "A new volunteer suggested recording what happened while it was still fresh.",
    "One guest heard a different account from the people sitting by the window.",
    "The manager asked our group to explain the timeline using everyday English.",
    "In class we compared the way two people remembered an ordinary morning.",
    "The conversation shifted after a colleague described an unexpected repair bill.",
    "The host started the discussion by inviting everyone to speak without notes.",
    "I noticed the room was quiet as soon as we switched to the final topic.",
)
_FOLLOWUPS = (
    "My first response was spontaneous because I had only just heard the question.",
    "The listener knew the people involved but was unfamiliar with the setting.",
    "Nobody interrupted, although several people were taking notes for later.",
    "I wanted the details to sound like something from an ordinary conversation.",
    "The other person paused to check whether everyone was following the story.",
    "We agreed to discuss the consequences once the facts were on the table.",
    "I had already introduced the subject in a brief message that morning.",
    "The audience seemed interested in how this connects to their own routines.",
    "A comment from the back encouraged me to continue with a specific example.",
    "The exchange became easier after we went over the order of events together.",
    "We had enough time to explain our views and ask each other one question.",
    "I wrote down the sentence from memory before returning to the discussion.",
    "Later I repeated the same point slowly so someone could write it down.",
    "The next speaker asked whether I would use the same expression in a letter.",
    "I tried to fit the details into one example instead of listing them separately.",
    "A short exchange like this can be difficult to recreate without context.",
)
_QUESTIONS = (
    "这句话哪里容易说错？请用一个例子讲讲。",
    "老师说原句不自然，可以说明原因和适用场景吗？",
    "我在聊天里写了下面这句。可以帮我理解要改的语法吗？",
    "Could you explain the rule behind this correction? 我想练习举一反三。",
    "为什么我会把这个句型用错？可以给个口语练习吗？",
    "我拿不准这个表达。请解释具体哪一处需要调整。",
)
_ESSAY_TOPICS = (
    (
        "Should cities charge drivers to enter crowded districts?",
        "City streets have limited space, and a charge could encourage some drivers to take the bus.",
        "The city should improve evening routes before introducing a fee.",
    ),
    (
        "Should schools give students more time for independent reading?",
        "Time set aside for reading lets students discover books that match their interests.",
        "Schools should let students choose some books while teachers introduce unfamiliar genres.",
    ),
    (
        "Do public libraries still matter in the digital age?",
        "Libraries lend books and offer a quiet place to work without a subscription.",
        "A reliable internet connection at each branch would extend that benefit to more residents.",
    ),
    (
        "Should employers offer flexible working hours?",
        "Flexible hours can help parents handle school pickups and medical appointments.",
        "Teams can agree on a few core hours to coordinate work across different schedules.",
    ),
    (
        "Can neighborhood repair workshops reduce waste?",
        "Repair workshops help residents extend the life of appliances and share practical skills.",
        "Organizers should reserve some sessions for learning basic maintenance safely.",
    ),
    (
        "Should secondary schools require community service?",
        "Volunteering can give students experience with problems they first discuss in class.",
        "Schools should offer accessible choices and make time for students to reflect.",
    ),
    (
        "Should science museums make admission free?",
        "A free ticket lowers the cost of a family visit and encourages repeat visits.",
        "Stable funding is needed to keep exhibits accessible and support staff.",
    ),
    (
        "Should towns protect small parks when building new housing?",
        "Small parks can improve daily life for residents who cannot easily reach the countryside.",
        "Planning rules can preserve public space while allowing more homes nearby.",
    ),
)


def build_offline_fixtures(
    per_task: int = 2600,
    seed: int = 4,
    tasks: Iterable[FeedbackTaskType] = FeedbackTaskType,
) -> Iterator[RawLearnerRecord]:
    """Combine authored scenarios and contexts, with explicit negative controls."""
    rng = random.Random(seed)
    for task in tasks:
        for index in range(per_task):
            scenario = GRAMMAR_SCENARIOS[index % len(GRAMMAR_SCENARIOS)]
            context, detail = rng.choice(_CONTEXTS), rng.choice(_FOLLOWUPS)
            if task == FeedbackTaskType.ESSAY_FEEDBACK:
                prompt, claim, conclusion = rng.choice(_ESSAY_TOPICS)
                body = (
                    f"{claim} {context} That encounter offers a starting point for this debate. "
                    f"In my notes I recorded the following example. {scenario.error} {detail} "
                    f"A single experience has limits as evidence for a general policy. {conclusion}"
                )
                target = body.replace(scenario.error, scenario.fix, 1)
            else:
                prompt = (
                    rng.choice(_QUESTIONS) if task == FeedbackTaskType.GRAMMAR_EXPLANATION else ""
                )
                if task == FeedbackTaskType.GRAMMAR_EXPLANATION:
                    body = f"{detail} {context} My question is about this wording: {scenario.error}"
                else:
                    body = f"{context} {scenario.error} {detail}"
                target = body.replace(scenario.error, scenario.fix, 1)
            record = RawLearnerRecord(
                task_type=task,
                cefr_level=scenario.cefr,
                learner_text=body,
                target_text=target,
                prompt=prompt,
                grammar_category=scenario.category,
                source_dataset=OFFLINE,
                source_mode="offline_seed",
                source_id=f"{task.value}-{index:05d}",
            )
            yield record
            if index % 29 == 0:
                yield record.model_copy(update={"learner_text": body.upper() + " !!"})
            if index % 73 == 0:
                yield record.model_copy(
                    update={"learner_text": f"Note {index}.", "target_text": ""}
                )
            if index % 97 == 0:
                yield record.model_copy(update={"learner_text": f"{body} TODO\n" * 25})
            if index % 89 == 0:
                yield record.model_copy(
                    update={
                        "learner_text": f"{body} I left this note unfinished.\nTODO",
                        "target_text": target.replace(scenario.fix, "TODO"),
                    }
                )


_INSTRUCTION = re.compile(
    r"^(?:remove|fix|correct|edit|rewrite|rephrase|paraphrase|make|improve|change|write|"
    r"revise|simplify|clarify|modify|ensure|provide|clean|replace|update|grammar improvements|"
    r"the following)\b",
    re.IGNORECASE,
)


def strip_coedit_instruction(source: str) -> str:
    prefix, separator, learner_text = source.strip().partition(": ")
    return (
        learner_text.strip()
        if separator and (_INSTRUCTION.match(prefix) or prefix.endswith("this text"))
        else source.strip()
    )


def band_to_cefr(band: float) -> CEFRLevel:
    for minimum, level in ((8, "C2"), (7, "C1"), (6, "B2"), (5, "B1")):
        if band >= minimum:
            return CEFRLevel(level)
    return CEFRLevel.A2


def _stream(dataset: str, cache_dir: str | None) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    return load_dataset(dataset, split="train", streaming=True, cache_dir=cache_dir)


def _text(row: Mapping, *names: str) -> str:
    return next(
        (
            row[name].strip()
            for name in names
            if isinstance(row.get(name), str) and row[name].strip()
        ),
        "",
    )


def _band(row: Mapping) -> float | None:
    for key in ("band", "band_score", "overall_band", "score"):
        value = row.get(key)
        if isinstance(value, str):
            match = re.fullmatch(r"\s*(<)?\s*(\d(?:\.\d+)?)\s*(?:/\s*9)?\s*", value)
            if not match:
                continue
            value = float(match[2]) - (0.5 if match[1] else 0)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 9:
            return float(value)
    return None


def iter_ielts(rows: Iterable[Mapping], dataset: str = IELTS) -> Iterator[RawLearnerRecord]:
    for index, row in enumerate(rows):
        prompt = _text(row, "prompt", "question", "task")
        essay = _text(row, "essay", "essay_text", "student_essay", "response", "text")
        band = _band(row)
        if not prompt or not essay or band is None:
            continue
        evaluation = _text(row, "evaluation", "feedback", "assessment")
        if not evaluation and isinstance(row.get("gpt_advices"), list):
            evaluation = "\n".join(
                advice for advice in row["gpt_advices"] if isinstance(advice, str)
            )
        yield RawLearnerRecord(
            task_type=FeedbackTaskType.ESSAY_FEEDBACK,
            cefr_level=band_to_cefr(band),
            learner_text=essay,
            prompt=prompt,
            band=band,
            evaluation=evaluation,
            source_dataset=dataset,
            source_id=str(row.get("essay_id", row.get("id", index))),
            source_mode="hf_structured",
        )


def _coedit_cefr(text: str, task: str) -> CEFRLevel:
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return CEFRLevel.A1
    advanced = sum(len(word) >= 8 for word in words)
    if len(words) >= 25 and advanced >= 5:
        return CEFRLevel.C1 if advanced < 8 else CEFRLevel.C2
    if len(words) >= 16:
        return CEFRLevel.B2
    if len(words) >= 10 or task != "gec":
        return CEFRLevel.B1
    return CEFRLevel.A2 if len(words) >= 6 else CEFRLevel.A1


def iter_coedit(rows: Iterable[Mapping]) -> Iterator[RawLearnerRecord]:
    for index, row in enumerate(rows):
        task = str(row.get("task", "")).lower()
        source, target = strip_coedit_instruction(_text(row, "src")), _text(row, "tgt")
        if task not in {"gec", "paraphrase", "clarity"} or not source or not target:
            continue
        if normalize_for_dedup(source) == normalize_for_dedup(target):
            continue
        yield RawLearnerRecord(
            task_type=FeedbackTaskType.SPOKEN_CORRECTION,
            cefr_level=_coedit_cefr(source, task),
            learner_text=source,
            target_text=target,
            grammar_category="" if task == "gec" else task,
            source_dataset=COEDIT,
            source_id=str(row.get("_id", index)),
            source_mode="hf_structured",
        )


def _grammar_record(record: RawLearnerRecord, index: int) -> RawLearnerRecord:
    return record.model_copy(
        update={
            "task_type": FeedbackTaskType.GRAMMAR_EXPLANATION,
            "prompt": _QUESTIONS[index % len(_QUESTIONS)],
        }
    )


def load_hf_records(
    cache_dir: str | None = None,
    *,
    per_task: int = 5000,
    stream: Callable[[str, str | None], Iterable[Mapping]] | None = None,
) -> Iterator[RawLearnerRecord]:
    """Use separate CoEdIT utterances for spoken feedback and grammar practice."""
    stream = stream or _stream
    # Interleave GEC rows into grammar so both tasks cover the available stream.
    spoken = grammar = 0
    for index, record in enumerate(iter_coedit(stream(COEDIT, cache_dir))):
        if (
            not record.grammar_category
            and grammar < per_task
            and (index % 2 == 0 or spoken >= per_task)
        ):
            yield _grammar_record(record, grammar)
            grammar += 1
        elif spoken < per_task:
            yield record
            spoken += 1
        if spoken == grammar == per_task:
            break
    essays = 0
    for dataset in (IELTS, IELTS_FALLBACK):
        if essays == per_task:
            break
        try:
            for record in islice(
                iter_ielts(stream(dataset, cache_dir), dataset), per_task - essays
            ):
                yield record
                essays += 1
        except (OSError, RuntimeError, ValueError, HTTPError) as exc:
            logger.warning("IELTS source %s unavailable (%s)", dataset, type(exc).__name__)
    if essays == 0:
        logger.warning("No scored IELTS rows found; authentic essay holdout is unavailable")
    # Add curriculum examples even when the GEC stream fills its quota. Authored records
    # supplement HF training only and preserve their own source labels.
    for task, size in (
        (FeedbackTaskType.ESSAY_FEEDBACK, min(2600, per_task - essays)),
        (FeedbackTaskType.GRAMMAR_EXPLANATION, min(2600, max(per_task // 5, per_task - grammar))),
    ):
        for record in build_offline_fixtures(size, tasks=(task,)):
            yield record.model_copy(update={"source_mode": "fallback_seed"})
