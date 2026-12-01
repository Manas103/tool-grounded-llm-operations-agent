"""The labeled retrieval sets and the corpus they are labeled against."""
import pytest

from ontology_agent.clinical_sample import load_clinical_sample
from ontology_agent.db import init_db, make_engine, make_session_factory
from ontology_agent.reference_store import build_reference_store

NON_DESCRIPTIVE_FIELDS = ("status", "stock", "active")


@pytest.fixture(scope="module")
def store():
    session, bundles = build_reference_store()
    yield session, bundles
    session.close()


def test_clinical_sample_loads_twenty_patients():
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    session = make_session_factory(engine)()
    counts = load_clinical_sample(session)
    assert counts["patient"] == 20
    assert sum(counts.values()) == 8283


def test_question_set_sizes(store):
    _, bundles = store
    eq, cl = bundles["equipment"].descriptive, bundles["clinical"].descriptive
    assert (len(eq), sum(q.is_refusal for q in eq)) == (368, 48)
    assert (len(cl), sum(q.is_refusal for q in cl)) == (322, 42)


def test_every_question_maps_to_its_tool_and_names_no_id(store):
    _, bundles = store
    for b in bundles.values():
        for q in b.descriptive:
            assert b.domain.descriptive_intent(q.text) == q.tool, q.text
            assert not b.domain.id_pattern.search(q.text), q.text


def test_gold_passage_exists_and_is_of_the_type_the_tool_takes(store):
    _, bundles = store
    for b in bundles.values():
        by_id = {p.doc_id: p for p in b.passages}
        for q in b.descriptive:
            if q.is_refusal:
                assert q.gold_id is None and q.expected_source_object_ids == []
                continue
            arg = b.domain.required_args[q.tool][0]
            assert by_id[q.gold_id].object_type == b.domain.arg_object_type[arg]
            assert q.gold_id in q.expected_source_object_ids


def test_literal_and_paraphrase_come_in_pairs_on_the_same_object(store):
    _, bundles = store
    for b in bundles.values():
        answerable = [q for q in b.descriptive if not q.is_refusal]
        lits = [q for q in answerable if q.style == "literal"]
        pars = [q for q in answerable if q.style == "paraphrase"]
        assert [q.gold_id for q in lits] == [q.gold_id for q in pars]
        assert all(a.text != b.text for a, b in zip(lits, pars))


def test_passages_leave_out_the_fields_questions_ask_about(store):
    session, bundles = store
    for b in bundles.values():
        assert len({p.doc_id for p in b.passages}) == len(b.passages)
    for p in bundles["equipment"].passages:
        lowered = p.text.lower()
        for word in ("status", "stock", "active", "closed"):
            assert word not in lowered, (word, p.text)
    # clinical displays may contain "status" ("Tobacco smoking status"), so
    # check the field values instead: no observation passage carries its value
    from ontology_agent.clinical_models import ClinicalObservation

    by_id = {p.doc_id: p.text for p in bundles["clinical"].passages}
    for obs in session.query(ClinicalObservation).limit(500):
        if obs.value_text and len(obs.value_text) > 3:
            assert obs.value_text not in by_id[obs.id], by_id[obs.id]


def test_retrieval_leaves_id_questions_unchanged(store):
    """Attaching retrieval must not change any answer to a question naming an id."""
    from ontology_agent.agent_graph import DeterministicChooser, build_agent_graph, run_agent
    from ontology_agent.retrieval.bm25 import BM25Retriever

    session, bundles = store
    for b in bundles.values():
        chooser = DeterministicChooser(b.domain, b.vocab, b.template_words)
        plain = build_agent_graph(b.domain, session, chooser)
        rag = build_agent_graph(b.domain, session, chooser, retriever=BM25Retriever(b.passages))
        for text, _, _ in b.id_questions[:60]:
            a, r = run_agent(plain, text), run_agent(rag, text)
            assert (a["refused"], a["source_object_ids"]) == (r["refused"], r["source_object_ids"])
