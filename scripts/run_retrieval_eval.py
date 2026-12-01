"""Retrieval quality on the labeled descriptive question sets.

    PYTHONPATH=. python scripts/run_retrieval_eval.py            # BM25, dense, hybrid
    PYTHONPATH=. python scripts/run_retrieval_eval.py --no-dense # BM25 only (no torch)

For every answerable descriptive question (one gold passage each) and every
retriever, ranks the domain's passage corpus and reports recall@1, recall@5,
recall@10 and MRR@10, by domain and by phrasing style (literal, paraphrase),
then per question template. Two retrieval settings:

- type-filtered (what the agent does): only passages of the object type the
  question's intent needs (a chamber question searches chamber passages);
- unfiltered: the whole corpus, for comparison.

Retrievers: BM25, two dense models (all-MiniLM-L6-v2, bge-small-en-v1.5)
and reciprocal rank fusion of BM25 and bge. Lines starting with "timing:"
are wall-clock measurements on the machine that ran it (index build time
is embedding time, or a cache load when `.cache/embeddings` holds them);
every other line is deterministic.
"""
from __future__ import annotations

import argparse
import time

from ontology_agent.reference_store import build_reference_store
from ontology_agent.retrieval.bm25 import BM25Retriever
from ontology_agent.retrieval.metrics import gold_rank, mean_reciprocal_rank, recall_at_k

K = 10


def ranks_for(retriever, questions, object_types=None):
    """Gold ranks; `object_types[i]` filters question i's search to one type."""
    object_types = object_types or [None] * len(questions)
    results: list = [None] * len(questions)
    groups: dict = {}
    for i, t in enumerate(object_types):
        groups.setdefault(t, []).append(i)
    for t, idxs in groups.items():
        texts = [questions[i].text for i in idxs]
        if hasattr(retriever, "search_many"):
            hits = retriever.search_many(texts, K, t)
        else:
            hits = [retriever.search(text, K, t) for text in texts]
        for i, h in zip(idxs, hits):
            results[i] = h
    return [gold_rank([h.passage.doc_id for h in hits], q.gold_id) for q, hits in zip(questions, results)]


def row(label: str, ranks) -> str:
    return (f"  {label:<34} n={len(ranks):>3}  R@1={recall_at_k(ranks, 1):.3f}  "
            f"R@5={recall_at_k(ranks, 5):.3f}  R@10={recall_at_k(ranks, 10):.3f}  "
            f"MRR@10={mean_reciprocal_rank(ranks, K):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--cache-dir", default=".cache/embeddings")
    args = parser.parse_args()

    session, bundles = build_reference_store()
    for name, b in bundles.items():
        answerable = [q for q in b.descriptive if not q.is_refusal]
        print(f"{name}: {len(b.passages)} passages; {len(answerable)} answerable descriptive "
              f"questions ({sum(q.style == 'literal' for q in answerable)} literal, "
              f"{sum(q.style == 'paraphrase' for q in answerable)} paraphrase)")
    print()

    for name, b in bundles.items():
        answerable = [q for q in b.descriptive if not q.is_refusal]
        t0 = time.perf_counter()
        retrievers = [BM25Retriever(b.passages)]
        build_times = [time.perf_counter() - t0]
        if not args.no_dense:
            from ontology_agent.retrieval.dense import load_dense
            from ontology_agent.retrieval.hybrid import HybridRetriever

            for model in ("all-MiniLM-L6-v2", "bge-small-en-v1.5"):
                t0 = time.perf_counter()
                retrievers.append(load_dense(model, b.passages, args.cache_dir))
                build_times.append(time.perf_counter() - t0)
            retrievers.append(HybridRetriever([retrievers[0], retrievers[2]]))
            build_times.append(0.0)

        types = [b.domain.arg_object_type[b.domain.required_args[q.tool][0]] for q in answerable]
        print(f"=== {name} ===")
        for retriever, build_time in zip(retrievers, build_times):
            t0 = time.perf_counter()
            ranks = ranks_for(retriever, answerable, types)
            elapsed = time.perf_counter() - t0
            unfiltered = ranks_for(retriever, answerable)
            by_style = {s: [r for q, r in zip(answerable, ranks) if q.style == s]
                        for s in ("literal", "paraphrase")}
            print(f"{retriever.name}, type-filtered")
            print(row("all", ranks))
            for style, rs in by_style.items():
                print(row(style, rs))
            for tool in sorted({q.tool for q in answerable}):
                rs = [r for q, r in zip(answerable, ranks) if q.tool == tool]
                print(row(f"  {tool}", rs))
            print(f"{retriever.name}, unfiltered")
            print(row("all", unfiltered))
            for style in ("literal", "paraphrase"):
                print(row(style, [r for q, r in zip(answerable, unfiltered) if q.style == style]))
            print(f"timing: {retriever.name} index build {build_time:.2f} s, "
                  f"{1000 * elapsed / len(answerable):.2f} ms per query (type-filtered)")
        print()
    session.close()


if __name__ == "__main__":
    main()
