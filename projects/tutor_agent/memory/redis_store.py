"""Redis-backed JSON records, with an explicit in-process fake Redis default."""

import fakeredis
import redis

from projects.tutor_agent.knowledge import CEFRLevel
from projects.tutor_agent.profile.models import LearnerProfile, SessionStateRecord


def create_redis_client(redis_url: str = "fakeredis://") -> redis.Redis:
    if not redis_url or redis_url.startswith("fakeredis"):
        return fakeredis.FakeRedis(decode_responses=True)
    return redis.Redis.from_url(redis_url, decode_responses=True)


class RedisTutorStore:
    def __init__(
        self, client: redis.Redis | None = None, *, ttl_seconds: int = 604800, max_turns: int = 40
    ):
        if ttl_seconds < 1 or max_turns < 2:
            raise ValueError("TTL must be positive and max_turns must be at least 2")
        self.client = client if client is not None else create_redis_client()
        self.ttl_seconds, self.max_turns = ttl_seconds, max_turns

    def get_or_create_profile(
        self,
        learner_id: str,
        default_cefr: CEFRLevel = CEFRLevel.B1,
        weak_grammar_tags: list[str] | None = None,
    ) -> LearnerProfile:
        raw = self.client.get(f"alix:profile:{learner_id}")
        if raw is not None:
            return LearnerProfile.model_validate_json(raw)
        profile = LearnerProfile(
            learner_id=learner_id,
            cefr_level=default_cefr,
            weak_grammar_tags=weak_grammar_tags or [],
        )
        self.save_profile(profile)
        return profile

    def save_profile(self, profile: LearnerProfile) -> None:
        self.client.setex(
            f"alix:profile:{profile.learner_id}", self.ttl_seconds, profile.model_dump_json()
        )

    def get_or_create_session(self, session_id: str, learner_id: str) -> SessionStateRecord:
        raw = self.client.get(f"alix:session:{session_id}")
        if raw is not None:
            session = SessionStateRecord.model_validate_json(raw)
            if session.learner_id != learner_id:
                raise ValueError("Session belongs to another learner")
            return session
        session = SessionStateRecord(session_id=session_id, learner_id=learner_id)
        self.save_session(session)
        return session

    def save_session(self, session: SessionStateRecord) -> None:
        # Do not mutate caller-owned history; citations remain independent of the window.
        record = session.model_copy(update={"turns": session.turns[-self.max_turns :]})
        self.client.setex(
            f"alix:session:{session.session_id}", self.ttl_seconds, record.model_dump_json()
        )

    def delete_session(self, session_id: str) -> None:
        self.client.delete(f"alix:session:{session_id}")
