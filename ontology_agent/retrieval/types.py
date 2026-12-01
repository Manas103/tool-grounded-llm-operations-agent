from __future__ import annotations

import dataclasses
import re
from typing import Protocol

# Compound tokens keep ids, dates and units whole ("tl-0012", "2019-03-02",
# "mg/ml"); each compound is also split into its alphanumeric parts so
# "tl-0012" matches "0012" and "2019-03-02" matches "2019".
_COMPOUND = re.compile(r"[^\W_]+(?:[-./:][^\W_]+)*")  # letters/digits, any script
_PART = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for compound in _COMPOUND.findall(text.lower()):
        parts = _PART.findall(compound)
        if len(parts) > 1:
            tokens.append(compound)
        tokens.extend(parts)
    return tokens


@dataclasses.dataclass(frozen=True)
class Passage:
    """One object's documentation. `doc_id` is the object's primary key, so a
    retrieved passage names exactly the id a typed tool takes."""

    doc_id: str
    domain: str
    object_type: str
    text: str


@dataclasses.dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    rank: int  # 1-based


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10, object_type: str | None = None) -> list[Hit]:
        ...
