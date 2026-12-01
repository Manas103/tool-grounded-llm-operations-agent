"""Retrieval metrics over ranked doc ids, each question having exactly one
gold passage (the described object's own documentation passage)."""
from __future__ import annotations


def gold_rank(ranked_ids: list[str], gold_id: str) -> int | None:
    """1-based rank of the gold id, or None if it was not retrieved."""
    for i, doc_id in enumerate(ranked_ids, 1):
        if doc_id == gold_id:
            return i
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Fraction of questions whose gold passage is in the top k."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None], cutoff: int | None = None) -> float:
    """MRR, counting a gold passage ranked below `cutoff` (or not retrieved) as 0."""
    if not ranks:
        return 0.0
    total = 0.0
    for r in ranks:
        if r is not None and (cutoff is None or r <= cutoff):
            total += 1.0 / r
    return total / len(ranks)
