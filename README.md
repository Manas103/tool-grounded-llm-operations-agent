# Tool-Grounded LLM Operations Agent

[![CI](https://github.com/Manas103/tool-grounded-llm-operations-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Manas103/tool-grounded-llm-operations-agent/actions/workflows/ci.yml)

An LLM agent that may read a typed object store only through a fixed catalog of typed tools,
each returning the ids its answer came from; may change the store only by proposing a
JSON-Schema-validated action that waits for a human; and refuses when a question cannot be
grounded. Retrieval over per-object documentation (RAG) lets a question describe an object ("chamber 2
on the plasma etcher in bay 3") instead of naming its id, and a grounding check refuses when no
retrieved passage matches every detail. Retrieval, tool choice and execution run as one compiled
LangGraph graph with a pluggable chooser: a deterministic one for the large benchmarks, `claude -p`
for small live samples. The same code runs on two reference domains: synthetic manufacturing
equipment (tools, chambers, recipes, parts, maintenance events) and 1,120 Synthea FHIR R4 patients.

## Results

Deterministic results reproduce line for line (CI checks them against `docs/`). Raw output for
every number is under [`docs/`](docs/); method and the full tables are in [DESIGN.md](DESIGN.md).

| check | result | raw output |
|---|---|---|
| equipment questions naming an id | 386 / 386: 312 cited exactly, 74 missing-object questions refused | `docs/qa_benchmark_output.txt` |
| clinical questions naming an id (1,120-patient store; same on the committed 20-patient sample) | 300 / 300: 242 cited exactly, 58 refused | `docs/clinical_qa_benchmark_output.txt`, `..._sample_output.txt` |
| compiled agent graph vs the direct router, clinical | 300 / 300 same outcome and citations | same files |
| malformed or adversarial action proposals reaching a human queue | 0 / 200 (equipment), 0 / 100 (clinical) | `docs/action_validation_output.txt`, `docs/write_confirmation_benchmark_output.txt` |
| valid clinical writes executed without confirmation | 0 / 140 | `docs/write_confirmation_benchmark_output.txt` |
| tool or action names outside the catalog | 120 / 120 refused, 13 / 13 real names accepted | `docs/out_of_scope_benchmark_output.txt` |
| retrieval, described objects, type-filtered, R@1 / R@5 / MRR@10 | equipment: BM25 0.634 / 0.875 / 0.739, bge-small 0.331 / 0.591 / 0.441, hybrid 0.500 / 0.747 / 0.609; clinical: BM25 0.982 / 0.996 / 0.989, bge-small 0.682 / 0.836 / 0.755 | `docs/rag/retrieval_eval_output.txt` |
| end to end, described objects, retrieval off vs BM25 + grounding check on the first passage that passes it | equipment 0 vs 245 / 320 cited correctly (43 wrong object, 14 / 48 absent objects answered); clinical 0 vs 255 / 280 (2 wrong, 0 / 42 answered) | `docs/rag/rag_end_to_end_output.txt` |
| real `claude -p` samples, 20 calls each | id questions: equipment 20 / 20, clinical through the graph 20 / 20; described objects with BM25: model 14 / 15 answerable + 5 / 5 absent, deterministic chooser 10 / 15 + 5 / 5 | `docs/live_llm_sample_output.txt`, `docs/clinical_langgraph_live_sample_output.txt`, `docs/rag/rag_live_sample_output.txt` |
| lookup cost vs a verified manual linear scan, 386 questions | 185.62x fewer row comparisons; wall clock 0.11x (the ORM is slower at this size, see DESIGN.md) | `docs/value_harness_output.txt` |

Two findings worth reading the details for. A plain BM25 beat both small embedding models
(all-MiniLM-L6-v2, bge-small-en-v1.5) on this documentation, which is mostly ids, numbers, dates
and fixed vocabulary; dense retrieval won only where questions used synonyms for part names
(R@1 1.000 vs 0.875). And retrieval without a grounding check cites something for nearly every
question about an object that does not exist (47 / 48 on equipment). The check cuts that to 12-14,
and applying it to each of the top 5 passages instead of only the first recovers most of the
answers it would otherwise refuse (equipment 191 to 245 of 320).

## What building it found

- The original LangGraph agent crashed with a `KeyError` when the model chose a write action
  (`place_order`) on the read path, instead of refusing. Fixed; regression test in
  `tests/test_agent_graph.py`.
- The first retrieval corpus described a chamber, recipe or maintenance event without its parent
  tool's type, bay and install date, so a question that identifies a chamber by its tool could not
  match: BM25 R@1 0.050 on chamber-status questions (`docs/rag/retrieval_eval_first_run_output.txt`).
  Every card now carries the same tool label; with that and the type filter the template reaches
  R@1 0.450, R@5 0.925.
- A bag-of-terms grounding check accepted "the Plasma Etch tool in Bay 3" for a tool in Bay 1
  whose card mentioned "chamber 3". Numbers are now bound to the word before them; absent-object answers with BM25 fell
  from 29 to 12 of 48 at no cost in correct citations (191 both).
- The paraphrase generator produced 12 clinical paraphrases identical to their literal question
  (patients with no middle name), and the tokenizer dropped accented letters. Both caught by tests.

## Architecture

```
question --> retrieve (only when no id is given): BM25 / dense / hybrid over per-object cards,
         |             filtered to the object type the question's intent needs
         --> choose_tool: deterministic chooser + grounding check, or claude -p with the passages
         --> scope guard (name must be in the read catalog) --> typed read tool
         --> answer with source ids, or a refusal (missing object, unknown tool, ungrounded)

proposed write --> JSON Schema (additionalProperties: false) --> queue --> human confirm --> execute
```

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=. python -m pytest tests -q
NO_DENSE=1 scripts/reproduce.sh        # tests and every deterministic benchmark into repro_out/, compared with docs/
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-embed.txt
scripts/reproduce.sh                   # the same plus both dense retrievers (models download on first run)
LLM=1 scripts/reproduce.sh             # also the 20-call claude -p samples (needs the claude CLI, logged in)
docker build -t tool-grounded-llm-operations-agent . && docker run --rm tool-grounded-llm-operations-agent
```

The clinical benchmarks run on the committed 20-patient sample by default. The full 1,120-patient
store needs a Synthea run and `scripts/init_clinical_db.py`, then `FULL=1 scripts/reproduce.sh`.

## Layout

| path | what |
|---|---|
| `ontology_agent/domain.py`, `agent_graph.py` | the two domain specs and the LangGraph agent (retrieve, choose, execute) |
| `ontology_agent/retrieval/` | tokenizer, BM25, dense (sentence-transformers), RRF hybrid, metrics, object cards, grounding check |
| `ontology_agent/rag_questions.py`, `reference_store.py` | described-object question sets (literal, paraphrase, absent) and the in-memory store they run on |
| `ontology_agent/models.py`, `tools.py`, `actions.py`, `approval.py` | equipment domain: tables, 12 read tools, 5 action schemas, approval queue |
| `ontology_agent/clinical_*.py`, `clinical_sample.py` | clinical domain: tables, FHIR loader, 11 read tools, 2 write intents, confirmation queue, scope guard |
| `ontology_agent/manual_baseline.py` | the linear-scan answerer for the lookup-cost comparison |
| `scripts/` | benchmarks, live samples, `reproduce.sh`, `check_outputs.py` |
| `data/clinical_sample.jsonl.gz` | 20 Synthea patients, 8,283 rows, for tests and CI |
| `docs/` | raw output behind every number |

## Scope, stated plainly

- All data is synthetic: the equipment store is seeded, the patients are Synthea output. No real
  plant, patient or clinician is involved, and no write ever reaches a real system.
- The question sets are templates. The described-object questions add a paraphrase half (synonyms,
  long dates, reordered names) to test retrieval, but they are not free-form user language.
- The large numbers come from the deterministic chooser. The real model ran on three 20-call
  samples; that shows the path works, not that it matches at scale.
- The embedding models are small, general-purpose and not fine-tuned. A larger or domain-tuned
  model might close the gap to BM25; that was not tested.
- The full clinical store and Synthea's output are not committed (several GB). The HAPI FHIR
  validator ran on 25 patients, not all 1,120.
