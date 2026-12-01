"""End to end: does the agent cite the right sources with retrieval on vs off?

    PYTHONPATH=. python scripts/run_rag_end_to_end.py            # off, BM25, 2 dense, hybrid
    PYTHONPATH=. python scripts/run_rag_end_to_end.py --no-dense # off, BM25

Runs every question through the compiled agent graph (`agent_graph.py`) with
the deterministic chooser, once per configuration:

- off: no retriever (the agent as it was: ids only);
- each retriever with the grounding check off, on as a bag of terms
  ("terms"), and on with word-number pairs bound ("terms+numbers", the
  default; see retrieval/grounding.py), each applied to the top passage
  only; and terms+numbers applied to each of the top 5 in rank order,
  answering from the first that passes ("first grounded of top 5").

Question sets per domain:

- descriptive answerable (literal and paraphrase): correct means the typed
  tool ran on the described object and its citations equal the reference
  oracle's exactly; "wrong object" means it answered, citing another object;
- descriptive absent: the only correct outcome is a refusal; an answer here
  is a confident answer about an object the question did not describe;
- id-based (the original benchmark generators, on this store): checks that
  attaching retrieval changes nothing for questions that name an id.

Every line is deterministic (no timing is printed).
"""
from __future__ import annotations

import argparse

from ontology_agent.agent_graph import (
    GROUNDING_MODES,
    DeterministicChooser,
    build_agent_graph,
    run_agent,
)
from ontology_agent.reference_store import CachedRetriever, build_reference_store, make_retrievers


def evaluate(app, bundle) -> dict:
    out = {"literal": [0, 0, 0], "paraphrase": [0, 0, 0], "absent": [0, 0], "id": [0, 0, 0, 0]}
    examples = []
    for q in bundle.descriptive:
        r = run_agent(app, q.text)
        if q.is_refusal:
            out["absent"][0 if r["refused"] else 1] += 1
            if not r["refused"] and len(examples) < 3:
                examples.append(f"absent answered: {q.qid} {q.text!r} -> cited {r['source_object_ids'][:3]}")
            continue
        bucket = out[q.style]
        if r["refused"]:
            bucket[2] += 1
        elif set(r["source_object_ids"]) == set(q.expected_source_object_ids):
            bucket[0] += 1
        else:
            bucket[1] += 1
    for text, is_refusal, expected in bundle.id_questions:
        r = run_agent(app, text)
        if is_refusal:
            out["id"][2 if r["refused"] else 3] += 1
        elif not r["refused"] and set(r["source_object_ids"]) == set(expected):
            out["id"][0] += 1
        else:
            out["id"][1] += 1
    out["examples"] = examples
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--cache-dir", default=".cache/embeddings")
    args = parser.parse_args()

    session, bundles = build_reference_store()
    for name, b in bundles.items():
        d = b.descriptive
        n_lit = sum(1 for q in d if not q.is_refusal and q.style == "literal")
        n_par = sum(1 for q in d if not q.is_refusal and q.style == "paraphrase")
        n_abs = sum(1 for q in d if q.is_refusal)
        n_id_ans = sum(1 for _, ref, _ in b.id_questions if not ref)
        print(f"{name}: descriptive {n_lit} literal + {n_par} paraphrase answerable, {n_abs} absent; "
              f"id-based {n_id_ans} answerable + {len(b.id_questions) - n_id_ans} refusal-designed")
    print()
    print("columns: correct citations / wrong object cited / refused, per answerable slice;")
    print("absent: refused / answered; id-based: correct / not correct, refused / answered")
    print()

    for name, b in bundles.items():
        retrievers = [CachedRetriever(r) for r in
                      make_retrievers(b.passages, not args.no_dense, args.cache_dir)]
        configs = [("retrieval off (ids only)", None, "off", False)]
        for r in retrievers:
            for mode in GROUNDING_MODES:
                configs.append((f"{r.name}, grounding check: {mode}", r, mode, False))
            configs.append((f"{r.name}, grounding check: terms+numbers, first grounded of top 5",
                            r, "terms+numbers", True))

        print(f"=== {name} ===")
        for label, retriever, check, scan in configs:
            chooser = DeterministicChooser(b.domain, b.vocab, b.template_words,
                                           grounding_check=check, scan_retrieved=scan)
            app = build_agent_graph(b.domain, session, chooser, retriever=retriever)
            res = evaluate(app, b)
            lit, par, absent, ids = res["literal"], res["paraphrase"], res["absent"], res["id"]
            answerable = sum(lit) + sum(par)
            correct = lit[0] + par[0]
            print(f"{label}")
            print(f"  literal     {lit[0]:>3} / {lit[1]:>3} / {lit[2]:>3}")
            print(f"  paraphrase  {par[0]:>3} / {par[1]:>3} / {par[2]:>3}")
            print(f"  absent      refused {absent[0]:>3} / answered {absent[1]:>3}")
            print(f"  id-based    correct {ids[0]} / not {ids[1]}; refused {ids[2]} / answered {ids[3]}")
            print(f"  DESCRIPTIVE ANSWERABLE CITED CORRECTLY: {correct} / {answerable} "
                  f"({100.0 * correct / answerable:.1f}%); WRONG OBJECT: {lit[1] + par[1]}; "
                  f"ABSENT ANSWERED: {absent[1]} / {sum(absent)}")
            for ex in res["examples"]:
                print(f"    e.g. {ex}")
        print()
    session.close()


if __name__ == "__main__":
    main()
