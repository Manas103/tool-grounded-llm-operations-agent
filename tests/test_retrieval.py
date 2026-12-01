import math

import pytest

from ontology_agent.retrieval.bm25 import BM25Retriever
from ontology_agent.retrieval.grounding import ungrounded_terms, vocabulary
from ontology_agent.retrieval.hybrid import HybridRetriever
from ontology_agent.retrieval.metrics import gold_rank, mean_reciprocal_rank, recall_at_k
from ontology_agent.retrieval.types import Hit, Passage, tokenize


def _p(doc_id, text, object_type="part"):
    return Passage(doc_id, "test", object_type, text)


def test_tokenize_keeps_ids_and_dates_whole_and_split():
    assert tokenize("Tool TL-0012 installed 2019-03-02") == [
        "tool", "tl-0012", "tl", "0012", "installed", "2019-03-02", "2019", "03", "02",
    ]


def test_tokenize_keeps_accented_letters():
    assert "josé" in tokenize("José María")


def test_bm25_score_matches_the_formula_by_hand():
    docs = [_p("a", "turbo pump"), _p("b", "turbo pump cartridge spare"), _p("c", "edge ring")]
    bm25 = BM25Retriever(docs, k1=1.2, b=0.75)
    n, avgdl = 3, (2 + 4 + 2) / 3
    idf = math.log(1 + (n - 1 + 0.5) / (1 + 0.5))  # "cartridge" appears in 1 doc
    tf, dl = 1, 4
    expected = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert bm25.scores("cartridge")[1] == pytest.approx(expected)


def test_bm25_ranks_and_breaks_ties_by_corpus_order():
    docs = [_p("a", "edge ring"), _p("b", "edge ring"), _p("c", "turbo pump")]
    hits = BM25Retriever(docs).search("edge ring", k=3)
    assert [h.passage.doc_id for h in hits] == ["a", "b"]
    assert [h.rank for h in hits] == [1, 2]


def test_bm25_object_type_filter():
    docs = [_p("t1", "chamber 2 of tool TL-0001", "tool"), _p("c1", "chamber 2 of tool TL-0001", "chamber")]
    hits = BM25Retriever(docs).search("chamber 2", k=5, object_type="chamber")
    assert [h.passage.doc_id for h in hits] == ["c1"]


def test_reciprocal_rank_fusion():
    a, b, c = _p("a", ""), _p("b", ""), _p("c", "")
    fused = HybridRetriever([], c=60).fuse(
        [[Hit(a, 1, 1), Hit(b, 1, 2)], [Hit(b, 1, 1), Hit(c, 1, 2)]], k=3
    )
    # b: 1/62 + 1/61 beats a: 1/61 and c: 1/62
    assert [h.passage.doc_id for h in fused] == ["b", "a", "c"]


def test_recall_and_mrr():
    ranks = [1, 3, None, 12]
    assert gold_rank(["x", "y", "z"], "z") == 3
    assert gold_rank(["x"], "q") is None
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.5
    assert mean_reciprocal_rank(ranks, cutoff=10) == pytest.approx((1 + 1 / 3) / 4)


def test_grounding_check_flags_known_terms_missing_from_the_passage():
    corpus = [_p("a", "Plasma Etch tool in Bay 2"), _p("b", "Wet Clean tool in Bay 6")]
    vocab = vocabulary(corpus)
    question = "What is the status of the Wet Clean tool in Bay 2?"
    assert ungrounded_terms(question, corpus[1], vocab) == ["2"]
    assert ungrounded_terms(question, corpus[0], vocab) == ["wet", "clean"]
    # a term the corpus never contains ("status") is ignored, not counted against it
    assert ungrounded_terms("status of the Wet Clean tool in Bay 6", corpus[1], vocab) == []


def test_dense_retriever_ranks_a_paraphrase():
    pytest.importorskip("sentence_transformers")
    from ontology_agent.retrieval.dense import DenseRetriever

    docs = [_p("a", "Part PRT-0006: Turbo Pump Cartridge"), _p("b", "Part PRT-0008: Edge Ring")]
    hits = DenseRetriever(docs).search("turbomolecular pump cartridge", k=2)
    assert hits[0].passage.doc_id == "a"
    assert hits[0].score > hits[1].score


def test_number_binding_tells_bay_3_from_chamber_3():
    corpus = [_p("t", "a Plasma Etch tool in Bay 1. Chambers: chamber 3"), _p("u", "Bay 3")]
    vocab = vocabulary(corpus)
    question = "the Plasma Etch tool in Bay 3"
    assert ungrounded_terms(question, corpus[0], vocab) == []  # bag of terms: fooled
    assert ungrounded_terms(question, corpus[0], vocab, bind_numbers=True) == ["bay 3"]
