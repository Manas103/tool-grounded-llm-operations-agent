"""Okapi BM25 over an inverted index, written out rather than imported so the
scoring is visible and tested (`tests/test_retrieval.py` checks a score by
hand).

score(q, d) = sum over query terms t of
    idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)), the non-negative
variant used by Lucene. A query term repeated in the query counts once per
occurrence. Ties are broken by corpus order so results are deterministic.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from ontology_agent.retrieval.types import Hit, Passage, tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75):
        self.passages = passages
        self.k1 = k1
        self.b = b
        self.doc_lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, passage in enumerate(passages):
            counts = Counter(tokenize(passage.text))
            self.doc_lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        n = len(passages)
        self.avgdl = sum(self.doc_lengths) / n if n else 0.0
        self.idf = {
            term: math.log(1.0 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def scores(self, query: str) -> dict[int, float]:
        acc: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for doc, tf in plist:
                norm = self.k1 * (1.0 - self.b + self.b * self.doc_lengths[doc] / self.avgdl)
                acc[doc] += idf * tf * (self.k1 + 1.0) / (tf + norm)
        return acc

    def search(self, query: str, k: int = 10, object_type: str | None = None) -> list[Hit]:
        """Top k passages; with `object_type`, only passages of that type
        (a metadata filter applied before ranking)."""
        scored = self.scores(query).items()
        if object_type is not None:
            scored = [(d, s) for d, s in scored if self.passages[d].object_type == object_type]
        ranked = sorted(scored, key=lambda item: (-item[1], item[0]))[:k]
        return [Hit(self.passages[doc], score, rank) for rank, (doc, score) in enumerate(ranked, 1)]
