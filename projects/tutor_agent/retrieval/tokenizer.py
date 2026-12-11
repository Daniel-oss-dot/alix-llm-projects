"""Shared deterministic English words and Chinese unigrams/bigrams."""

import re


def bilingual_tokenize(text: str) -> list[str]:
    tokens = []
    for match in re.finditer(r"[a-z0-9']+|[\u4e00-\u9fff]+", text.lower()):
        word = match[0]
        if "\u4e00" <= word[0] <= "\u9fff":
            tokens.extend(word)
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
        else:
            tokens.append(word)
    return tokens
