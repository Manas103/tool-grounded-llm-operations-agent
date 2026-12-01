"""Reciprocal rank fusion (Cormack et al., 2009) of several retrievers.

fused(d) = sum over retrievers r of 1 / (c + rank_r(d)), c = 60, over each
retriever's top `depth` hits. Rank-based, so BM25 scores and cosine
similarities never have to be put on one scale.
"""
from __future__ import annotations

from collections import defaultdict

from ontology_agent.retrieval.types import Hit


class HybridRetriever:
    def __init__(self, retrievers: list, c: int = 60, depth: int = 100):
        self.retrievers = retrievers
        self.c = c
        self.depth = depth
        self.name = "hybrid:rrf(" + "+".join(r.name for r in retrievers) + ")"

    def fuse(self, ranked_lists: list[list[Hit]], k: int) -> list[Hit]:
        fused: dict[str, float] = defaultdict(float)
        first_seen: dict[str, tuple[int, int]] = {}
        passages = {}
        for li, hits in enumerate(ranked_lists):
            for hit in hits:
                doc = hit.passage.doc_id
                fused[doc] += 1.0 / (self.c + hit.rank)
                passages[doc] = hit.passage
                first_seen.setdefault(doc, (hit.rank, li))
        ranked = sorted(fused, key=lambda d: (-fused[d], first_seen[d]))[:k]
        return [Hit(passages[d], fused[d], rank) for rank, d in enumerate(ranked, 1)]

    def search(self, query: str, k: int = 10, object_type: str | None = None) -> list[Hit]:
        return self.fuse([r.search(query, self.depth, object_type) for r in self.retrievers], k)

    def search_many(
        self, queries: list[str], k: int = 10, object_type: str | None = None
    ) -> list[list[Hit]]:
        per_retriever = []
        for r in self.retrievers:
            if hasattr(r, "search_many"):
                per_retriever.append(r.search_many(queries, self.depth, object_type))
            else:
                per_retriever.append([r.search(q, self.depth, object_type) for q in queries])
        return [self.fuse([lists[i] for lists in per_retriever], k) for i in range(len(queries))]
