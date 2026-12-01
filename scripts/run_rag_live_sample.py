"""Retrieval with a real LLM choosing the tool: 20 genuine `claude -p` calls.

    PYTHONPATH=. python scripts/run_rag_live_sample.py

Draws, with a fixed seed, 15 answerable paraphrase questions and 5 absent
questions from the descriptive sets (8 + 3 equipment, 7 + 2 clinical; no
hand-picking). Each goes through the compiled agent graph with BM25
retrieval (top 5, type-filtered, as in the deterministic benchmark) and
`ClaudeCLIChooser`: the model sees the tool catalog, the question and the
five passages, and must name a tool and an id from a passage that matches
every detail, or answer null. The deterministic chooser (with the
grounding check) answers the same 20 questions for comparison, at no cost.

Needs the `claude` CLI on PATH and logged in. Raw output is committed to
docs/rag/rag_live_sample_output.txt.
"""
from __future__ import annotations

import random

from ontology_agent.agent_graph import (
    ClaudeCLIChooser,
    DeterministicChooser,
    build_agent_graph,
    run_agent,
)
from ontology_agent.reference_store import build_reference_store
from ontology_agent.retrieval.bm25 import BM25Retriever

SEED = 20261201
PLAN = {"equipment": (8, 3), "clinical": (7, 2)}


def outcome(result, q) -> str:
    if q.is_refusal:
        return "CORRECT (refused)" if result["refused"] else "WRONG (answered an absent object)"
    if result["refused"]:
        return "REFUSED"
    if set(result["source_object_ids"]) == set(q.expected_source_object_ids):
        return "CORRECT"
    return "WRONG OBJECT"


def main() -> None:
    session, bundles = build_reference_store()
    rng = random.Random(SEED)
    totals = {"llm": [0, 0, 0, 0], "det": [0, 0, 0, 0]}  # answerable ok, n, absent ok, n
    calls = 0
    for name, (n_ans, n_abs) in PLAN.items():
        b = bundles[name]
        pool_ans = [q for q in b.descriptive if not q.is_refusal and q.style == "paraphrase"]
        pool_abs = [q for q in b.descriptive if q.is_refusal]
        sample = rng.sample(pool_ans, n_ans) + rng.sample(pool_abs, n_abs)
        retriever = BM25Retriever(b.passages)
        llm = ClaudeCLIChooser(b.domain)
        det = DeterministicChooser(b.domain, b.vocab, b.template_words)
        llm_app = build_agent_graph(b.domain, session, llm, retriever=retriever)
        det_app = build_agent_graph(b.domain, session, det, retriever=retriever)
        print(f"=== {name}: {n_ans} answerable paraphrase + {n_abs} absent ===")
        for q in sample:
            r_llm = run_agent(llm_app, q.text)
            r_det = run_agent(det_app, q.text)
            gold_in_top5 = q.gold_id in [p.doc_id for p in r_llm["passages"]] if q.gold_id else None
            print(f"[{q.qid}] {'ABSENT' if q.is_refusal else 'ANSWERABLE'}: {q.text!r}")
            print(f"    gold {q.gold_id} in top-5 passages: {gold_in_top5}")
            print(f"    llm:  tool={r_llm['tool']} args={r_llm['args']} -> {outcome(r_llm, q)}"
                  + (f" ({r_llm['refusal_reason']})" if r_llm["refused"] else ""))
            print(f"    raw:  {llm.raw_outputs[-1][:300]!r}")
            print(f"    det:  tool={r_det['tool']} args={r_det['args']} -> {outcome(r_det, q)}")
            for key, r in (("llm", r_llm), ("det", r_det)):
                ok = outcome(r, q).startswith("CORRECT")
                idx = 2 if q.is_refusal else 0
                totals[key][idx] += ok
                totals[key][idx + 1] += 1
        calls += llm.calls
        print()
    print(f"REAL LLM SUBPROCESS CALLS MADE: {calls}")
    for key, label in (("llm", "claude -p chooser"), ("det", "deterministic chooser + grounding check")):
        a_ok, a_n, r_ok, r_n = totals[key]
        print(f"{label}: answerable cited correctly {a_ok} / {a_n}; absent refused {r_ok} / {r_n}")
    session.close()


if __name__ == "__main__":
    main()
