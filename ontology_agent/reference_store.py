"""The store, corpora and question sets the retrieval scripts and tests share.

One in-memory SQLite database holds both reference domains: the seeded
equipment graph (`seed.DEFAULT_SEED`) and the committed 20-patient Synthea
sample. Everything here is deterministic; building it takes a few seconds.
"""
from __future__ import annotations

import dataclasses

from sqlalchemy.orm import Session

from ontology_agent import clinical_questions, questions
from ontology_agent.clinical_sample import load_clinical_sample
from ontology_agent.db import init_db, make_engine, make_session_factory
from ontology_agent.domain import CLINICAL, EQUIPMENT, DomainSpec
from ontology_agent.rag_questions import (
    DescriptiveQuestion,
    build_clinical_questions,
    build_equipment_questions,
    template_words,
)
from ontology_agent.retrieval.grounding import vocabulary
from ontology_agent.retrieval.passages import clinical_passages, equipment_passages
from ontology_agent.retrieval.types import Hit, Passage
from ontology_agent.seed import DEFAULT_SEED, seed_database

CLINICAL_SAMPLE_QUESTION_SEED = 20261017


@dataclasses.dataclass
class DomainBundle:
    domain: DomainSpec
    passages: list[Passage]
    vocab: frozenset[str]
    template_words: frozenset[str]
    descriptive: list[DescriptiveQuestion]
    # id-based questions (the original benchmark generators): (text, is_refusal, expected ids)
    id_questions: list[tuple[str, bool, list[str]]]


def build_reference_store() -> tuple[Session, dict[str, DomainBundle]]:
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    session = make_session_factory(engine)()

    graph = seed_database(session, seed=DEFAULT_SEED)
    removed = questions.create_and_delete_holdout_objects(session, graph, seed=DEFAULT_SEED)
    eq_ids = questions.build_question_set(session, graph, removed, seed=DEFAULT_SEED)

    load_clinical_sample(session)
    c_removed = clinical_questions.create_and_delete_holdout_objects(
        session, seed=CLINICAL_SAMPLE_QUESTION_SEED
    )
    c_pools = clinical_questions.load_id_pools(session)
    cl_ids = clinical_questions.build_question_set(
        session, c_pools, c_removed, seed=CLINICAL_SAMPLE_QUESTION_SEED
    )

    bundles = {}
    for domain, passages, descriptive, id_qs in (
        (EQUIPMENT, equipment_passages(session), build_equipment_questions(session), eq_ids),
        (CLINICAL, clinical_passages(session), build_clinical_questions(session), cl_ids),
    ):
        bundles[domain.name] = DomainBundle(
            domain=domain,
            passages=passages,
            vocab=vocabulary(passages),
            template_words=template_words(domain.name),
            descriptive=descriptive,
            id_questions=[(q.text, q.is_refusal, q.expected_source_object_ids) for q in id_qs],
        )
    return session, bundles


def make_retrievers(passages: list[Passage], dense: bool = True,
                    cache_dir: str | None = ".cache/embeddings") -> list:
    """BM25, then (with `dense`) both dense models and the BM25 + bge hybrid."""
    from ontology_agent.retrieval.bm25 import BM25Retriever

    bm25 = BM25Retriever(passages)
    if not dense:
        return [bm25]
    from ontology_agent.retrieval.dense import load_dense
    from ontology_agent.retrieval.hybrid import HybridRetriever

    minilm = load_dense("all-MiniLM-L6-v2", passages, cache_dir)
    bge = load_dense("bge-small-en-v1.5", passages, cache_dir)
    return [bm25, minilm, bge, HybridRetriever([bm25, bge])]


class CachedRetriever:
    """Memoizes a retriever's results per (query, k) so several agent
    configurations can share one retrieval pass."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name
        self._cache: dict[tuple[str, int, str | None], list[Hit]] = {}

    def search(self, query: str, k: int = 10, object_type: str | None = None) -> list[Hit]:
        key = (query, k, object_type)
        if key not in self._cache:
            self._cache[key] = self.inner.search(query, k, object_type)
        return self._cache[key]
