"""Lossless rare-shingle pruning followed by exact 3-shingle Jaccard verification."""

import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import nsmallest
from math import ceil

_WORDS = re.compile(r"[^\W_]+")
Shingles = frozenset[tuple[str, ...]]


def normalize_for_dedup(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(_WORDS.findall(text.replace("'", "")))


def normalized_hash(text: str) -> str:
    return sha256(normalize_for_dedup(text).encode()).hexdigest()


def shingles(text: str) -> Shingles:
    normalized = normalize_for_dedup(text)
    words = normalized.split()
    if len(words) >= 3:
        return frozenset(zip(words, words[1:], words[2:]))
    return frozenset(zip(normalized, normalized[1:], normalized[2:])) or frozenset({(normalized,)})


def jaccard_similarity(left: Shingles, right: Shingles) -> float:
    overlap = len(left & right)
    union = len(left) + len(right) - overlap
    return overlap / union if union else 1.0


class NearDuplicateIndex:
    """Probe the rarest buckets needed to guarantee exact recall.

    At threshold t, a matching record must share at least ceil(t * len(query))
    shingles. Probing any len(query) - ceil(t * len(query)) + 1 shingles must
    therefore find it. Picking the rarest buckets keeps boilerplate from
    dominating candidate generation, even when its frequency grows over time.
    """

    def __init__(self, jaccard_threshold: float = 0.82):
        if not 0 < jaccard_threshold <= 1:
            raise ValueError("Jaccard threshold must be in (0, 1]")
        self.jaccard_threshold = jaccard_threshold
        self._buckets: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._items: list[Shingles] = []

    def _matches(self, values: Shingles) -> bool:
        length = len(values) - ceil(self.jaccard_threshold * len(values) - 1e-12) + 1
        buckets = nsmallest(length, (self._buckets.get(token, ()) for token in values), key=len)
        candidates = {index for bucket in buckets for index in bucket}
        for index in candidates:
            previous = self._items[index]
            if (
                min(len(values), len(previous))
                < self.jaccard_threshold * max(len(values), len(previous)) - 1e-12
            ):
                continue
            if jaccard_similarity(values, previous) >= self.jaccard_threshold:
                return True
        return False

    def _store(self, values: Shingles) -> None:
        index = len(self._items)
        self._items.append(values)
        for token in values:
            self._buckets[token].append(index)

    def add(self, text: str) -> None:
        self._store(shingles(text))

    def is_near_duplicate(self, text: str) -> bool:
        return self._matches(shingles(text))

    def add_if_unique(self, text: str) -> bool:
        values = shingles(text)
        if self._matches(values):
            return False
        self._store(values)
        return True


def max_cross_similarity(left: list[str], right: list[str]) -> float:
    """Measure the true maximum, including scores below the leakage threshold."""
    left_sets = [shingles(text) for text in left]
    postings: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, values in enumerate(left_sets):
        for value in values:
            postings[value].append(index)
    maximum = 0.0
    for text in right:
        values = shingles(text)
        counts = Counter(index for value in values for index in postings.get(value, ()))
        for index, shared in counts.items():
            maximum = max(maximum, shared / (len(values) + len(left_sets[index]) - shared))
    return maximum
