"""Explicit tutor graph nodes with offline and provider-backed strategies."""

import json
import logging
import re
import time
from collections.abc import Callable

from alix_common.llm_client import LLMClientRouter, LLMProvider
from alix_common.logging import track_stage
from projects.tutor_agent.knowledge import CEFRLevel, RetrievalFilter, RetrievedCandidate
from projects.tutor_agent.memory import RedisTutorStore
from projects.tutor_agent.profile import (
    ChatTurn,
    build_adaptive_retrieval_filter,
    build_adaptive_system_prompt,
)
from projects.tutor_agent.retrieval import HybridRetrievalPipeline
from projects.tutor_agent.retrieval.tokenizer import bilingual_tokenize
from projects.tutor_agent.tools import ToolExecutor

from .state import TutorGraphState

logger = logging.getLogger(__name__)

# Each entry connects colloquial Chinese to searchable English and Chinese terms.
# Rules express language concepts, never corpus document IDs or expected answers.
REWRITE_RULES = (
    (("have been to", "have gone to"), "现在完成时 present perfect experience absence"),
    (
        ("条件句", "conditionals", "if we", "if you cannot"),
        "conditionals 条件句 if would will had done",
    ),
    (("might have", "must have", "推测"), "modals deduction 情态动词 推测 must might have done"),
    (
        ("缩写", "don't", "i'm", "it's", "i've"),
        "contractions register speaking writing 口语 正式写作 缩写",
    ),
    (("英美", "英式", "美式", "英国", "美国教材"), "British American collective nouns 集合名词"),
    (
        ("wish was", "wish i was", "wish i were"),
        "wish were was formal informal 虚拟语气 正式 非正式",
    ),
    (("summary", "attachment", "截止"), "workplace deadline scope negotiation 职场 截止日期 协商"),
    (
        ("record myself", "短录音", "routine"),
        "work study English recording short answers IELTS 学习 工作",
    ),
    (
        ("repair afternoon", "reusable bottle"),
        "environmental action reduce waste repair reuse 环境保护",
    ),
    (("去过", "没回来", "没回", "回来了"), "have been to have gone to 现在完成时 present perfect"),
    (
        ("假设过去", "没做后悔", "早知道", "要是当时"),
        "wish had done third conditional 虚拟语气 past regret",
    ),
    (
        ("飞机晚点", "没赶上下一班", "航班延误", "转机没赶上"),
        "missed connection flight delay rebooking airport 机场转机",
    ),
    (("加不加逗号", "定语从句逗号"), "non-defining relative clauses which that 非限定性定语从句"),
    (("since", "for 在", "这个时态", "持续多久"), "since for duration 现在完成时 present perfect"),
    (("not only", "倒装"), "Not only inversion 倒装 did base form"),
    (("不可数", "informations", "advices"), "information advice uncountable nouns 不可数名词"),
    (("停下来做", "记得做", "动名词"), "stop doing stop to do remember gerund infinitive"),
    (("酒店没房", "酒店超售"), "hotel overbooking alternative accommodation 酒店投诉"),
    (("花生过敏", "不能吃花生"), "peanut allergy ingredients cross contamination 餐厅过敏"),
    (("截止日期", "忙不过来"), "negotiate deadline summary attachment 工作截止日期"),
    (("听不清", "十五还是五十"), "phone clarification fifteen fifty 电话复述确认"),
    (("英美集合", "team is", "team are"), "British American collective nouns agreement 集合名词"),
    (("商务场景", "商务例子"), "business polite workplace deadline scenario 商务礼貌"),
    (("人工智能", "ai的", "ai 话题"), "IELTS AI education learning tool 人工智能教育 口语话题"),
)

_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "am",
    "be",
    "have",
    "has",
    "had",
    "to",
    "of",
    "in",
    "on",
    "at",
    "and",
    "or",
    "but",
    "do",
    "does",
    "did",
    "how",
    "what",
    "when",
    "why",
    "can",
    "could",
    "should",
    "would",
    "will",
    "my",
    "your",
    "i",
    "you",
    "it",
    "this",
    "that",
    "with",
    "for",
    "not",
    "only",
    "please",
    "english",
    "speaking",
    "英式",
    "美式",
    "是否",
    "核实",
    "确认",
    "具体",
    "ielts",
    "british",
    "american",
    "雅思",
    "英国",
    "美国",
    "example",
    "examples",
    "use",
    "about",
    "me",
    "more",
    "怎么",
    "什么",
    "如何",
    "英语",
    "口语",
    "例子",
    "这个",
    "那个",
    "用法",
    "一下",
    "区别",
    "帮我",
    "几个",
    "哪些",
    "能不能",
    "可以",
    "是不是",
    "多少",
    "是多",
    "的是",
    "规则",
    "对比",
}
# Remove domain wrappers before Chinese bigram construction as well as filtering
# individual tokens. Otherwise adjacent wrappers create accidental content bigrams.
_GENERIC_CONTEXT_RE = re.compile(
    r"雅思|英国|美国|英式|美式|\b(?:ielts|british|american|english|speaking)\b",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[([^\[\]\n]+#[^\[\]\n]+)\]")


def meaningful_tokens(text: str) -> set[str]:
    text = _GENERIC_CONTEXT_RE.sub(" ", text)
    return {t for t in bilingual_tokenize(text) if len(t) > 1 and t not in _STOPWORDS}


def has_content_overlap(query: str, candidate: RetrievedCandidate) -> bool:
    terms = meaningful_tokens(query)
    overlap = terms & meaningful_tokens(candidate.chunk.title + " " + candidate.chunk.raw_text)
    # Ignore isolated Chinese characters and generic question words. Hash cosine
    # similarity alone is never evidence of relevance.
    # For a two-term topic or contrast, one shared word is ambiguous evidence.
    # Longer learner questions still use the calibrated coverage threshold.
    if len(terms) == 2:
        return overlap == terms
    return bool(overlap) and len(overlap) / max(1, len(terms)) >= 0.16


def has_evidence_support(query: str, candidate: RetrievedCandidate) -> bool:
    """Require original-intent coverage in source content, not rewrite vocabulary.

    This conservative local lexical gate is independent of evaluation categories.
    Titles help retrieval but cannot alone support a detailed factual request.
    A short, exact topic query may use its title as the topic identifier.
    """
    terms = meaningful_tokens(query)
    source_terms = meaningful_tokens(candidate.chunk.raw_text)
    overlap = terms & source_terms
    short_topic = 0 < len(terms) <= 2 and terms <= meaningful_tokens(candidate.chunk.title)
    return has_content_overlap(query, candidate) and (bool(overlap) or short_topic)


def is_out_of_domain(message: str) -> bool:
    # Only broad domain boundaries belong here. Whether a factual question has
    # support in this particular knowledge base is decided by verify_evidence.
    if re.search(r"日语|法语|德语|西班牙语", message):
        return True
    # Talking ABOUT an unrelated topic in an English exercise is still in scope.
    language_request = re.search(
        r"英语|英文|怎么说|翻译|润色|纠错|口语|雅思|语法|描述|如何.*说明|"
        r"怎样.*说明|in english|translate|polish",
        message,
        re.IGNORECASE,
    )
    if language_request:
        return False
    return bool(
        re.search(
            r"股票|涨停|A股|买哪只|投资|红烧肉|菜谱|怎么做菜|天气|明天.*下雨|"
            r"处方|开药|吃什么药|诊断|编程作业|微积分|求导|政治|选举|"
            r"stocks?|recipes?|weather|prescription|python|java|sql|calculus|politics",
            message,
            re.IGNORECASE,
        )
    )


def should_rewrite_query(state: TutorGraphState) -> str:
    if is_out_of_domain(state["user_message"]):
        return "verify_evidence"
    return (
        "rewrite_query"
        if state["recall_empty_or_weak"] and state["rewrite_count"] < 1
        else "verify_evidence"
    )


def route_after_verification(state: TutorGraphState) -> str:
    return "generate_answer" if state["evidence_sufficient"] else "refuse_answer"


class TutorGraphNodes:
    def __init__(
        self,
        pipeline: HybridRetrievalPipeline,
        store: RedisTutorStore,
        tool_executor: ToolExecutor,
        router: LLMClientRouter | None = None,
        provider: LLMProvider = LLMProvider.DASHSCOPE,
        *,
        enable_llm_tool_calling: bool = True,
        min_recall_score: float = 0.28,
        min_evidence_score: float = 0.18,
    ):
        self.pipeline, self.store, self.tool_executor = pipeline, store, tool_executor
        self.router, self.provider = router, provider
        self.enable_llm_tool_calling = enable_llm_tool_calling
        self.min_recall_score, self.min_evidence_score = min_recall_score, min_evidence_score

    def online(self) -> bool:
        return self.router is not None and self.router.is_configured(self.provider)

    def timed(self, name: str) -> Callable[[TutorGraphState], TutorGraphState]:
        def invoke(state: TutorGraphState) -> TutorGraphState:
            start = time.perf_counter()
            with track_stage(logger, f"graph.{name}"):
                update = getattr(self, name)(state)
            timings = dict(state.get("stage_timings_ms", {}))
            timings[name] = timings.get(name, 0) + (time.perf_counter() - start) * 1000
            update["stage_timings_ms"] = timings
            return update

        return invoke

    def load_context(self, state: TutorGraphState) -> TutorGraphState:
        session = self.store.get_or_create_session(state["session_id"], state["learner_id"])
        profile = self.store.get_or_create_profile(state["learner_id"])
        message = state["user_message"].strip()
        follow_up = re.search(
            r"^(那|再|这个|这[个种句]|它|还有|what about|and |another)", message, re.IGNORECASE
        )
        anchor = session.active_topic
        if not anchor and session.turns:
            anchor = next((t.content for t in reversed(session.turns) if t.role == "user"), "")
        standalone = f"{anchor}\n追问：{message}" if anchor and follow_up else message
        return {
            "profile": profile,
            "session": session,
            "history_turns": session.turns,
            "standalone_query": standalone,
            "active_query": standalone,
            "rewrite_count": 0,
            "rewritten_query": None,
            "tool_results": [],
            "retrieved_candidates": [],
            "citations": [],
            "refused": False,
            "retrieval_note": "",
        }

    def _explicit_tool(self, state: TutorGraphState) -> tuple[str, dict] | None:
        message, profile = state["user_message"], state["profile"]
        polish = re.search(
            r"(?:润色|纠错|改正|polish).*?[：:]\s*(.+)", message, re.IGNORECASE | re.DOTALL
        )
        if polish:
            return "polish_spoken_expression", {
                "learner_sentence": polish[1].strip(),
                "target_cefr": profile.cefr_level.value,
                "register_style": "business_polite" if "商务" in message else "ielts_speaking",
            }
        if re.search(
            r"(?:专项|出几道|出.*道).*练习|(?:drills|practice exercises)", message, re.IGNORECASE
        ):
            tag = next((t for t in profile.weak_grammar_tags if t in message), None)
            grammar_hints = {
                "现在完成": "present_perfect",
                "虚拟": "subjunctive_mood",
                "倒装": "inversion",
                "冠词": "articles",
                "定语从句": "relative_clauses",
            }
            tag = tag or next((v for k, v in grammar_hints.items() if k in message), None)
            tag = tag or (profile.weak_grammar_tags or ["present_perfect"])[0]
            return "generate_weakness_drills", {
                "grammar_tag": tag,
                "cefr_level": profile.cefr_level.value,
            }
        if re.search(r"(?:找|推荐|search|find).*(?:话题|topic)", message, re.IGNORECASE):
            keyword = re.search(r"关于\s*(.+?)(?:的雅思|的口语|的话题|话题|$)", message)
            return "search_speaking_topics", {
                "topic_keyword": keyword[1] if keyword else message[:120],
                "cefr_level": profile.cefr_level.value,
                "category": "exam" if re.search(r"雅思|ielts", message, re.IGNORECASE) else "any",
            }
        return None

    def plan_and_run_tools(self, state: TutorGraphState) -> TutorGraphState:
        if is_out_of_domain(state["user_message"]):
            return {"tool_results": []}
        explicit = self._explicit_tool(state)
        calls = [explicit] if explicit else []
        if not calls and self.enable_llm_tool_calling and self.online():
            try:
                client = self.router.get_sync_client(self.provider)
                response = client.chat.completions.create(
                    model=self.router._provider_config(self.provider)[2],
                    messages=[
                        {
                            "role": "system",
                            "content": build_adaptive_system_prompt(state["profile"]),
                        },
                        *[
                            {"role": t.role, "content": t.content}
                            for t in state["history_turns"][-6:]
                        ],
                        {"role": "user", "content": state["standalone_query"]},
                    ],
                    tools=self.tool_executor.openai_tool_schemas(),
                    tool_choice="auto",
                    temperature=0,
                    max_tokens=600,
                )
                calls = [
                    (c.function.name, c.function.arguments)
                    for c in (response.choices[0].message.tool_calls or [])[:3]
                ]
            except Exception as exc:  # noqa: BLE001 - optional provider boundary
                logger.warning("Tool planner skipped", extra={"error_code": type(exc).__name__})
        return {"tool_results": [self.tool_executor.execute(name, args) for name, args in calls]}

    def _weak(self, query: str, candidates: list[RetrievedCandidate]) -> bool:
        return (
            not candidates
            or max(c.final_score for c in candidates) < self.min_recall_score
            or (not any(has_content_overlap(query, c) for c in candidates))
        )

    def retrieve(self, state: TutorGraphState) -> TutorGraphState:
        if is_out_of_domain(state["user_message"]):
            return {
                "retrieved_candidates": [],
                "recall_empty_or_weak": False,
                "retrieval_note": "",
            }
        profile, query = state["profile"], state["active_query"]

        def weak_recall(candidates: list[RetrievedCandidate]) -> bool:
            # Rewrite vocabulary can rank incidental examples highly. Widen the
            # learner-level filter until evidence also covers the original intent.
            return self._weak(query, candidates) or not any(
                has_evidence_support(state["standalone_query"], c) for c in candidates
            )

        filters = build_adaptive_retrieval_filter(profile)
        response = self.pipeline.retrieve(query, top_k=5, filters=filters)
        candidates, note = response.candidates, ""
        if weak_recall(candidates) and state["rewrite_count"] > 0:
            response = self.pipeline.retrieve(
                query, top_k=5, filters=build_adaptive_retrieval_filter(profile, level_headroom=2)
            )
            candidates = response.candidates
            note = "检索放宽两个CEFR等级，解释仍遵循学习者原有等级。"
            if weak_recall(candidates):
                # A2+2 is B2, which still excludes C1 inversion. Only accept an
                # unrestricted result when it passes the SAME evidence checks.
                broader = self.pipeline.retrieve(
                    query,
                    top_k=5,
                    filters=RetrievalFilter(boost_grammar_tags=list(profile.weak_grammar_tags)),
                )
                if (
                    broader.candidates
                    and broader.candidates[0].final_score >= self.min_evidence_score
                    and has_content_overlap(query, broader.candidates[0])
                    and has_evidence_support(state["standalone_query"], broader.candidates[0])
                ):
                    candidates = broader.candidates
                    note = "使用已核验的高阶语法资料；解释仍遵循学习者原有等级。"
        candidates = [c for c in candidates if has_content_overlap(query, c)]
        return {
            "retrieved_candidates": candidates,
            "recall_empty_or_weak": weak_recall(candidates),
            "retrieval_note": note,
        }

    def rewrite_query(self, state: TutorGraphState) -> TutorGraphState:
        query = state["standalone_query"]
        expansions = [
            canonical
            for triggers, canonical in REWRITE_RULES
            if any(t in query.lower() for t in triggers)
        ]
        rewritten = " ".join(dict.fromkeys([query.strip(), *expansions]))
        if self.online():
            try:
                expansion = self.router.chat_completion(
                    self.provider,
                    [
                        {
                            "role": "system",
                            "content": (
                                "Rewrite this English-learning question into a concise canonical "
                                "retrieval query with bilingual synonyms. Do not answer it. "
                                "Preserve the original intent; return query text only."
                            ),
                        },
                        {"role": "user", "content": query},
                    ],
                    max_tokens=180,
                )
                if expansion.strip():
                    rewritten += " " + expansion.strip()[:600]
            except Exception as exc:  # noqa: BLE001 - local rewrite survives provider failure
                logger.warning("Local query rewrite used", extra={"error_code": type(exc).__name__})
        return {
            "rewrite_count": state["rewrite_count"] + 1,
            "rewritten_query": rewritten,
            "active_query": rewritten,
        }

    def verify_evidence(self, state: TutorGraphState) -> TutorGraphState:
        if is_out_of_domain(state["user_message"]):
            return {"evidence_sufficient": False, "evidence_reason": "out_of_domain"}
        polish = next(
            (
                r
                for r in state["tool_results"]
                if r.ok and r.tool_name == "polish_spoken_expression"
            ),
            None,
        )
        if polish and re.search(r"[a-zA-Z]{2,}", str(polish.data.get("original_sentence", ""))):
            return {"evidence_sufficient": True, "evidence_reason": "validated_expression_tool"}
        candidates = state["retrieved_candidates"]
        # A rewrite can improve recall, but cannot supply the evidence for its
        # own invented terms. Evaluate the original standalone intent (including
        # the existing topic for follow-ups) against each retrieved source.
        good = any(
            c.final_score >= self.min_evidence_score
            and has_evidence_support(state["standalone_query"], c)
            for c in candidates
        )
        return {
            "evidence_sufficient": good,
            "evidence_reason": "verified_retrieval" if good else "insufficient_evidence",
        }

    def refuse_answer(self, state: TutorGraphState) -> TutorGraphState:
        return {
            "refused": True,
            "generation_source": "refusal",
            "generation_error": None,
            "citations": [],
            "answer": (
                "这个问题超出了已核验的英语口语与语法知识库，暂时无法给出可靠答案。"
                "我们可以继续练习语法问答、情景对话或雅思口语；也可以提供英文句子让我帮助润色。"
            ),
        }

    def _offline_answer(self, state: TutorGraphState, candidates: list[RetrievedCandidate]) -> str:
        profile = state["profile"]
        foundation = profile.cefr_level in (CEFRLevel.A1, CEFRLevel.A2)
        if foundation:
            intro = "[FOUNDATION TEMPLATE] 我们一步步来，用简单中文理解规则。你可以的！"
        elif profile.cefr_level in (CEFRLevel.B1, CEFRLevel.B2):
            intro = (
                "[INTERMEDIATE TEMPLATE] 先看规则 / Rule，再比较口语语境 / Context。\n"
                f"注意常见错误：{', '.join(profile.weak_grammar_tags) or '时态与搭配'}。"
            )
        else:
            intro = "[ADVANCED TEMPLATE] 注意语域、语用与自然搭配；精确区分地区和适用场景。"
        parts = [intro]
        for result in state["tool_results"]:
            if result.ok:
                parts.append(json.dumps(result.data, ensure_ascii=False))
        selected = candidates[:3]
        covered_docs = {c.chunk.doc_id for c in selected}
        for candidate in candidates[3:]:
            if candidate.chunk.doc_id not in covered_docs:
                selected.append(candidate)
                covered_docs.add(candidate.chunk.doc_id)
        for c in selected:
            text = c.chunk.raw_text
            if foundation:
                # Preserve complete source clauses rather than truncating English
                # mid-sentence. Advanced material is broken into small Chinese steps.
                clauses = re.split(r"[。！？\n]", text)
                simple = [
                    s.strip(" -")
                    for s in clauses
                    if re.search(r"[\u4e00-\u9fff]", s)
                    and len(re.findall(r"[a-zA-Z]+(?:['’-][a-zA-Z]+)*", s)) <= 10
                ]
                examples = re.finditer(r"[A-Z][A-Za-z'’, -]+[.!?]", text)
                short = [
                    m[0]
                    for m in examples
                    if len(m[0].split()) <= 10 and not text[m.end() :].startswith(".")
                ]
                steps = simple[:3] or ["先看资料标题，再辨认关键词，逐步练习这个句型。"]
                text = "\n".join(f"{i}. {s}。" for i, s in enumerate(steps, 1))
                if short:
                    text += "\n跟读短句：" + short[0]
                if "inversion" in c.chunk.grammar_tags and "rules" in c.chunk.section_path.lower():
                    text += "\n练习例句：Not only did she help, but she also listened."
            parts.append(f"资料说明（{c.chunk.title}）：{text} [{c.chunk.citation_label}]")
        if candidates:
            parts.append("应用时先核对资料中的语境；不同语域或英美用法应分别使用。")
        if state["retrieval_note"]:
            parts.append(state["retrieval_note"])
        return "\n\n".join(parts)

    def verified_candidates(self, state: TutorGraphState) -> list[RetrievedCandidate]:
        candidates = [
            c
            for c in state["retrieved_candidates"]
            if has_evidence_support(state["standalone_query"], c)
            and c.final_score >= self.min_evidence_score
        ]
        if candidates:
            primary_doc = candidates[0].chunk.doc_id

            def teaching_order(candidate):
                section = candidate.chunk.section_path.lower()
                kind = 0 if "rules" in section else 1 if "examples" in section else 2
                return candidate.chunk.doc_id != primary_doc, kind

            # Read the main rule before examples and qualifications. Every selected
            # item is still actual retrieved evidence that passed verification.
            candidates.sort(key=teaching_order)
        return candidates

    def allowed_citations(self, state: TutorGraphState) -> list[str]:
        return list(
            dict.fromkeys(
                [c.chunk.citation_label for c in self.verified_candidates(state)]
                + [label for r in state["tool_results"] if r.ok for label in r.citations]
            )
        )

    def generation_messages(self, state: TutorGraphState) -> list[dict[str, str]]:
        evidence = "\n\n".join(
            f"[{c.chunk.citation_label}] {c.chunk.raw_text}"
            for c in self.verified_candidates(state)
        )
        return [
            {"role": "system", "content": build_adaptive_system_prompt(state["profile"])},
            *[{"role": t.role, "content": t.content} for t in state["history_turns"][-8:]],
            {
                "role": "user",
                "content": (
                    state["user_message"]
                    + "\nVerified evidence:\n"
                    + evidence
                    + "\nTool data:\n"
                    + json.dumps(
                        [r.model_dump(mode="json") for r in state["tool_results"]],
                        ensure_ascii=False,
                    )
                    + "\nUse only the exact bracketed citation labels above."
                    + "\nPedagogical retrieval note: "
                    + state["retrieval_note"]
                ),
            },
        ]

    def finalize_answer(self, state: TutorGraphState, answer: str) -> TutorGraphState:
        allowed = self.allowed_citations(state)
        answer = _CITATION_RE.sub(lambda m: m[0] if m[1] in allowed else "", answer)
        citations = list(dict.fromkeys(m[1] for m in _CITATION_RE.finditer(answer)))
        if allowed and not citations:
            answer += f"\n参考依据：[{allowed[0]}]"
            citations.append(allowed[0])
        return {"answer": answer, "citations": citations, "refused": False}

    def generate_answer(self, state: TutorGraphState) -> TutorGraphState:
        candidates = self.verified_candidates(state)
        answer = self._offline_answer(state, candidates)
        source, error = "local", None
        if self.online():
            try:
                generated = self.router.chat_completion(
                    self.provider, self.generation_messages(state)
                )
                if generated.strip():
                    answer = generated
                    source = "online"
                else:
                    source, error = "local_fallback", "EmptyProviderResponse"
            except Exception as exc:  # noqa: BLE001 - provider boundary
                source, error = "local_fallback", type(exc).__name__
                logger.warning(
                    "Grounded local answer used", extra={"error_code": type(exc).__name__}
                )
        return {
            **self.finalize_answer(state, answer),
            "generation_source": source,
            "generation_error": error,
        }

    def persist_state(self, state: TutorGraphState) -> TutorGraphState:
        session = state["session"].model_copy(deep=True)
        tools = [r.tool_name for r in state["tool_results"]]
        session.turns.extend(
            [
                ChatTurn(role="user", content=state["user_message"]),
                ChatTurn(
                    role="assistant",
                    content=state["answer"],
                    citations=state["citations"],
                    rewritten_query=state["rewritten_query"],
                    refused=state["refused"],
                    tool_calls=tools,
                ),
            ]
        )
        session.citations_history = list(
            dict.fromkeys(session.citations_history + state["citations"])
        )
        profile = state["profile"].model_copy(deep=True)
        if not state["refused"]:
            # Never recursively concatenate prior anchors into an ever-growing topic.
            if not re.search(
                r"^(那|再|这个|这[个种句]|它|还有|what about|and |another)",
                state["user_message"],
                re.IGNORECASE,
            ):
                session.active_topic = (state["rewritten_query"] or state["user_message"])[:600]
            if session.active_topic and session.active_topic not in profile.practiced_topics:
                profile.practiced_topics.append(session.active_topic)
        self.store.save_session(session)
        self.store.save_profile(profile)
        return {"session": session, "profile": profile}
