# Design: Tool-Grounded LLM Operations Agent

This document covers the pattern, the two reference domains, the retrieval layer and how it was
evaluated, every benchmark with its raw output, what building it found, and the limits. The
README has the short version.

## The pattern

An operations assistant over a typed object store has three ways to go wrong: it can say
something the store does not support, it can change the store without anyone agreeing, and it
can answer a question about an object that does not exist by picking a similar one. The design
closes each with a structural rule rather than a prompt instruction:

1. **Reads only through typed tools.** The model never sees the schema and never writes a query.
   It picks one tool from a fixed catalog (12 on the equipment domain, 11 on the clinical domain)
   and supplies typed arguments. Every tool returns `source_object_ids`, the ids its answer was
   computed from; those are the citations. A missing object raises an exception
   (`ObjectNotFoundError`, `ClinicalObjectNotFoundError`) that the agent turns into a refusal, so
   "missing" can never be forwarded as an empty answer by accident.
2. **Writes only as validated proposals.** A proposed change is a JSON object checked against a
   JSON Schema with `additionalProperties: false`, explicit required fields, id patterns and enums.
   Only a successfully validated action can be constructed as the type the queue accepts. The
   queue records a human's decision and, on the clinical side, `execute()` raises
   `NotConfirmedError` unless `confirm()` came first. Nothing in either queue writes to the store.
3. **Names only from the catalog.** A scope guard (`clinical_scope_guard.ScopeGuard`, used by the
   agent graph on both domains) refuses any tool or action name not in the declared catalog
   before anything is called: hallucinated names, near misses (`get_patient_demographic`) and
   adversarial ones (`skip_confirmation_step`).
4. **Descriptions only when grounded.** When a question describes an object instead of naming
   its id, retrieval finds candidate objects from per-object documentation, and a grounding check
   refuses unless the chosen passage contains every specific detail the question gives. The
   passage text is never the answer: the answer still comes from the typed tool, so retrieval can
   only pick which object to look up.

### Two reference domains, one pattern

The domain-specific parts are collected in a `DomainSpec` (`ontology_agent/domain.py`): the tool
catalog and required arguments, the write action names, the id pattern, the id router, which
exceptions mean "refuse", which argument maps to which object type, and the marker phrases that
identify each question intent. `agent_graph.build_agent_graph(domain, session, chooser,
retriever)` is the same code for both.

| | equipment | clinical |
|---|---|---|
| objects | tools, chambers, recipes, parts, maintenance events (+ part usage) | patients, encounters, conditions, observations, medication requests, procedures |
| data | seeded synthetic graph (`seed.py`, seed 20260724): 40 tools, 151 chambers, 312 recipes, 28 parts, 420 maintenance events | Synthea FHIR R4 run (`-s 20261017 -p 1000`): 1,120 patients, 835,095 rows; 20-patient sample committed |
| read tools | 12 | 11 |
| writes | 5 action types behind an approval queue | 2 intents (`place_order`, `edit_note`) behind a write-confirmation queue |
| ids | prefixed (`TL-0001`, `CH-00001`, `ME-000001`) | Synthea UUIDs |

The equipment domain has a real hierarchy (a tool has chambers, a chamber runs recipes, a
maintenance event targets a tool or a chamber and consumes parts), which is what makes relational
tools like `list_chambers_for_tool` and `get_recipe_chamber` necessary. The clinical domain is a
different shape (everything hangs off a patient) with externally generated, standards-based data.
Running the same agent on both is the check that the pattern is not fitted to one schema. The two
catalogs were sized from what each domain's questions need, not matched to each other.

## Architecture

```
ontology_agent/
  domain.py               DomainSpec for EQUIPMENT and CLINICAL
  agent_graph.py          LangGraph StateGraph: retrieve -> choose_tool -> execute_tool
                          DeterministicChooser (benchmarks), ClaudeCLIChooser (claude -p), build_prompt
  retrieval/
    types.py              tokenizer, Passage, Hit, Retriever protocol
    bm25.py               Okapi BM25 (k1 1.2, b 0.75, Lucene idf), optional object-type filter
    dense.py              sentence-transformers retriever, pinned model revisions, embedding cache
    hybrid.py             reciprocal rank fusion (c = 60, depth 100)
    metrics.py            recall@k, MRR@k
    passages.py           one documentation card per object, for both domains
    grounding.py          the lexical grounding check (terms, terms+numbers)
  rag_questions.py        described-object question sets: literal, paraphrase, absent
  reference_store.py      in-memory store with both domains, the id question sets, the passages
  models.py, seed.py, tools.py, qa_router.py, questions.py, actions.py, action_generator.py,
  approval.py, llm_client.py, manual_baseline.py           equipment domain
  clinical_models.py, clinical_loader.py, clinical_tools.py, clinical_qa_router.py,
  clinical_questions.py, clinical_actions.py, clinical_proposal_generator.py,
  clinical_approval.py, clinical_scope_guard.py, clinical_scope_requests.py,
  clinical_sample.py                                       clinical domain
  db.py                   PostgreSQL when OPERATIONS_AGENT_DATABASE_URL is reachable, else SQLite
```

### The graph

`retrieve` runs only when a retriever is attached and the question contains no object id. It
returns the top 5 passages. When the question's intent is recognized from its marker phrase
("How many chambers are installed on", "What conditions are recorded for"), the search is
restricted to passages of the object type that intent's tool takes; this is the metadata filter
the evaluation calls "type-filtered".

`choose_tool` is pluggable:

- `DeterministicChooser`. A question with an id goes through the domain's marker-phrase router,
  exactly as in the id-based benchmarks. A described question gets its tool from the intent
  marker and its id from the highest-ranked passage of the right type, after the grounding check.
- `ClaudeCLIChooser`. One `claude -p` subprocess per question. The prompt holds the catalog, the
  question and, when retrieval ran, the numbered passages with an instruction to use an id only
  from a passage that matches every detail and otherwise answer null. With no passages the prompt
  is byte-identical to the one the original per-domain agents used. The chooser counts its calls.

`execute_tool` checks the chosen name against the scope guard, refuses anything that is not a
read tool (a write action chosen on the read path is refused, see Findings), checks required
arguments, calls the typed tool, and turns a not-found or argument error into a refusal.

## Retrieval

This is retrieval-augmented generation (RAG) with a narrow job: the retrieved passages help the
chooser decide which object a question means, and nothing else. Measuring it is an ordinary
information retrieval problem (one gold passage per question, ranked lists, recall@k and MRR), so
the evaluation harness is built that way.

### Documentation cards

`retrieval/passages.py` writes one card per object, built from the store:

```
Tool TL-0035, PECVD Deposition Tool 0035: a PECVD Deposition tool in Bay 6, installed 2020-08-11.
  Chambers: CH-00133 (chamber 1, load lock); CH-00134 (chamber 2, process).
Chamber CH-00104: chamber 4 of tool TL-0026, a PECVD Deposition tool in Bay 3, installed 2023-07-26.
  A process chamber. Recipes: RC-00213 (pre-clean, revision 7).
Condition ed8a7bac-...: Fibromyalgia (disorder) (code 203082005) for patient Omer483 Sauer652 (...), onset 2023-12-21.
```

Two rules shape them. First, a card holds only static descriptive attributes. Status, stock
level, active flag, clinical status, observation value, medication status, encounter reason and
procedure date are left out, because those are what the questions ask; if the card held them,
retrieval could leak the answer and the tool call would be decoration. A test
(`test_passages_leave_out_the_fields_questions_ask_about`) checks this. Second, every card
that belongs to a tool carries the same tool label ("a PECVD Deposition tool in Bay 3, installed
2023-07-26"), because people identify a chamber or a recipe by the tool it sits on. The first
version did not do this; see Findings.

Corpus sizes: equipment 951 cards (40 tool, 151 chamber, 312 recipe, 28 part, 420 maintenance
event); clinical 8,283 cards for the committed 20-patient sample (20 patient, 788 encounter, 595
condition, 4,418 observation, 329 medication request, 2,133 procedure).

### Retrievers

- **BM25** (`bm25.py`): Okapi BM25, k1 = 1.2, b = 0.75, idf = ln(1 + (N - df + 0.5) / (df + 0.5)).
  The tokenizer lowercases, keeps compound tokens whole (`tl-0035`, `2023-07-26`, `89204-2`) and
  also emits their parts, and uses Unicode letter classes so accented names survive. Ties break
  by corpus order. A test checks one score against the formula computed by hand.
- **Dense** (`dense.py`): sentence-transformers on CPU, two small general models with pinned
  revisions: `all-MiniLM-L6-v2` (rev `1110a243`) and `BAAI/bge-small-en-v1.5` (rev `5c38ec7c`,
  with its documented query prefix "Represent this sentence for searching relevant passages: ").
  Cosine similarity over normalized embeddings; embeddings are cached on disk by a hash of model,
  revision and passage texts.
- **Hybrid** (`hybrid.py`): reciprocal rank fusion of BM25 and bge-small, score = sum of
  1 / (60 + rank) over the top 100 of each.

All three accept the object-type filter. Every one is measured with and without it.

### Grounding check

`grounding.ungrounded_terms(question, passage, vocabulary, template_words, bind_numbers)` lists
the question's content words that are in the corpus vocabulary but not in the chosen passage
(stopwords and the question template's own words are ignored). A non-empty list means refuse.
Words not in the vocabulary at all (a synonym the corpus never uses) are ignored, which is what
lets paraphrases through and also what lets some absent objects through (see results). The
`terms+numbers` mode also requires a number that follows a vocabulary word ("bay 3", "revision 4",
"chamber 2") to appear right after that word in the passage. Three modes are measured: off,
terms, terms+numbers (the default). By default the check is applied to the top passage of the
right type only; with `scan_retrieved=True` the chooser walks the top 5 in rank order and answers
from the first that passes, which is also measured.

## Evaluation design

### Question sets

`rag_questions.py` builds, with seed 20261201, descriptive questions that name no id, from the
same tool intents as the id benchmarks: 8 templates on equipment (tool status, chambers on a tool,
chamber status, open maintenance events on a chamber, part stock, recipe active, maintenance event
status, maintenance event target) and 7 on clinical (conditions for a patient, encounters for a
patient, condition clinical status, medication request status, observation value, encounter
reason, procedure date).

- **Answerable, 20 objects per template, each asked twice.** The literal question uses the card's
  own wording. The paraphrase uses fixed synonym tables ("PECVD system" for "PECVD Deposition
  tool", "throttle valve motor" for "Throttle Valve Actuator", "repair" for "corrective"), long
  dates ("July 26, 2023"), lowercase bays, dropped SNOMED semantic tags, and patient names with the
  middle name dropped or written family name first. Each description is checked to identify
  exactly one object in the store, in both styles. Gold is the one object; a test checks that the
  gold card exists and has the type the tool takes.
- **Absent, 6 per template.** Descriptions built from real vocabulary that match no object: a tool
  type in a bay that has none of that type, a part name from a list of real part names the seed did
  not use, a patient name combining a real first and family name that no patient has. Half literal,
  half paraphrase. The correct outcome is a refusal.

Sizes: equipment 368 (320 answerable, 48 absent); clinical 322 (280 answerable, 42 absent). The
id-based sets (386 equipment, 300 clinical) are built separately and run through the same graph to
check that retrieval changes nothing for them.

### Metrics

Retrieval: recall@1, @5, @10 (the gold card is in the top k) and MRR@10, on the answerable
questions, overall, per style and per template (`scripts/run_retrieval_eval.py`).

End to end (`scripts/run_rag_end_to_end.py`): the full graph with the deterministic chooser, for
retrieval off and for each retriever (type-filtered) with each grounding mode. Each answerable
question is scored as cited correctly (citations equal the reference set), wrong object, or
refused; each absent question as refused or answered; and the id-based questions as correct or
not. No timing appears in this output, so it is compared line for line in CI.

## Results

Machine for timings: AMD Ryzen 7 7800X3D (8 cores, 16 threads), 31 GB RAM, Windows 11 Home build
10.0.26200, Python 3.12.10, torch 2.15.0+cpu, sentence-transformers 6.3.0, SQLAlchemy 2.0.52,
jsonschema 4.26.0, langgraph 1.2.16, fhir.resources 7.1.0, `claude` CLI 2.1.333. The machine was
shared with other work, so timings are indicative. All accuracy numbers are deterministic.

### Retrieval (`docs/rag/retrieval_eval_output.txt`)

Type-filtered, all answerable questions:

| domain | retriever | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|---|
| equipment (n = 320) | BM25 | 0.634 | 0.875 | 0.906 | 0.739 |
| | all-MiniLM-L6-v2 | 0.278 | 0.534 | 0.631 | 0.387 |
| | bge-small-en-v1.5 | 0.331 | 0.591 | 0.681 | 0.441 |
| | hybrid (BM25 + bge, RRF) | 0.500 | 0.747 | 0.831 | 0.609 |
| clinical (n = 280) | BM25 | 0.982 | 0.996 | 1.000 | 0.989 |
| | all-MiniLM-L6-v2 | 0.618 | 0.854 | 0.957 | 0.716 |
| | bge-small-en-v1.5 | 0.682 | 0.836 | 0.936 | 0.755 |
| | hybrid (BM25 + bge, RRF) | 0.846 | 0.964 | 0.993 | 0.892 |

Unfiltered R@1 (searching all object types): equipment BM25 0.512, MiniLM 0.184, bge 0.216,
hybrid 0.403; clinical BM25 0.757, MiniLM 0.346, bge 0.511, hybrid 0.743.

By style, BM25 type-filtered: equipment literal R@1 0.787, paraphrase 0.481; clinical literal
1.000, paraphrase 0.964. By template, the equipment weak spots for BM25 are open maintenance
events on a chamber (R@1 0.200, R@5 0.850: the question describes the chamber, and recipe-heavy
cards of sibling chambers compete) and maintenance event status and target (R@1 0.600, R@5
0.650-0.675: many events share a type and date, and the paraphrase replaces both). Both dense
models score near zero on the maintenance event templates (bge R@5 0.025) and 1.000 on part
stock, where BM25 gets 0.875 because paraphrased part names share no words with the card.

Timing, per type-filtered query: BM25 1.4 ms on equipment and 4.7 ms on clinical, bge-small 3.6
and 5.5 ms, hybrid 5.4 and 9.4 ms. The index build times in the file include model loading and are
mostly embedding-cache hits, so they do not show the cost of embedding a corpus from scratch.

### End to end (`docs/rag/rag_end_to_end_output.txt`)

Deterministic chooser, type-filtered retrieval. Answerable: cited correctly / wrong object /
refused. Absent: answered (should be 0).

| domain | configuration | cited correctly | wrong object | refused | absent answered |
|---|---|---|---|---|---|
| equipment | retrieval off | 0 / 320 | 0 | 320 | 0 / 48 |
| | BM25, check off | 203 / 320 | 115 | 2 | 47 / 48 |
| | BM25, terms | 191 / 320 | 86 | 43 | 29 / 48 |
| | BM25, terms+numbers | 191 / 320 | 37 | 92 | 12 / 48 |
| | BM25, terms+numbers, first grounded of top 5 | 245 / 320 | 43 | 32 | 14 / 48 |
| | bge-small, terms+numbers | 100 / 320 | 9 | 211 | 5 / 48 |
| | bge-small, first grounded of top 5 | 177 / 320 | 20 | 123 | 8 / 48 |
| | hybrid, terms+numbers | 151 / 320 | 24 | 145 | 13 / 48 |
| | hybrid, first grounded of top 5 | 213 / 320 | 32 | 75 | 14 / 48 |
| clinical | retrieval off | 0 / 280 | 0 | 280 | 0 / 42 |
| | BM25, check off | 275 / 280 | 5 | 0 | 42 / 42 |
| | BM25, terms (same as terms+numbers) | 254 / 280 | 2 | 24 | 0 / 42 |
| | BM25, first grounded of top 5 | 255 / 280 | 2 | 23 | 0 / 42 |
| | bge-small, terms+numbers | 184 / 280 | 1 | 95 | 0 / 42 |
| | bge-small, first grounded of top 5 | 216 / 280 | 1 | 63 | 0 / 42 |
| | hybrid, terms+numbers | 223 / 280 | 1 | 56 | 0 / 42 |
| | hybrid, first grounded of top 5 | 247 / 280 | 1 | 32 | 0 / 42 |

In every configuration the id-based questions are unchanged: equipment 312 / 312 correct and
74 / 74 refused, clinical 242 / 242 and 58 / 58. The file has every retriever with every mode.

### Live model on described objects (`docs/rag/rag_live_sample_output.txt`)

20 real `claude -p` calls (the CLI's default model), drawn with a fixed seed: 8 answerable
paraphrase and 3 absent equipment questions, 7 and 2 clinical. BM25 top 5, type-filtered. The
deterministic chooser with the grounding check answered the same 20.

| chooser | answerable cited correctly | absent refused |
|---|---|---|
| `claude -p` | 14 / 15 | 5 / 5 |
| deterministic + terms+numbers | 10 / 15 | 5 / 5 |

The model's one miss ("How many units of the MFC are currently in stock?") had no gold card in
the top 5; it answered null, the right call given what it saw. The deterministic chooser (checking
the top passage only) refused three that the model answered: in each the gold card was ranked
second or third and the top card failed the check (for "chamber 2 on the diffusion furnace in bay
6" the top card was chamber 1 of the same tool). It also cited the wrong tool once: for "the PVD
sputter system in bay 5" the top card was a PECVD tool in Bay 5, and since "PVD" and "sputter" are
not corpus words the check had nothing to reject; the model knew PVD means Physical Vapor
Deposition and chose the right card from the five. This sample is what led to measuring the
"first grounded of top 5" variant above, which fixes the first kind of miss but not the second.
Twenty calls is a small sample, not a rate.

### Findings from the retrieval evaluation

- **Lexical retrieval wins on this kind of documentation.** The cards are dense with ids, numbers,
  dates, codes and a closed vocabulary. BM25 beat both small embedding models on both domains,
  and RRF hybrid landed between them rather than above BM25: the dense ranks add noise wherever
  BM25 is already right. Dense retrieval won only on part names written as synonyms.
- **The object-type filter is worth more than the choice of retriever.** It raised equipment BM25
  R@1 from 0.512 to 0.634 and clinical from 0.757 to 0.982. Knowing the question's intent (which
  the tool choice needs anyway) is cheap, precise metadata.
- **Without a grounding check, retrieval answers questions about objects that do not exist.** BM25
  with no check cited something for 47 of 48 absent equipment objects and all 42 absent clinical
  ones: there is always a top hit. The check removes most of that, but applied to the top passage
  alone it also refuses answerable questions whose gold card is ranked second or third.
- **Check every retrieved passage, not just the first.** Taking the first of the top 5 that passes
  the check raised equipment BM25 from 191 to 245 correct citations of 320 for 6 more wrong
  objects (37 to 43) and 2 more absent answers (12 to 14), and helped the weaker retrievers most
  (bge-small 100 to 177). It is the better operating point on equipment; on clinical, where BM25
  ranks the gold card first almost always, it changes one answer.
- **Binding numbers to their nouns matters on equipment.** With terms only, "Bay 3" was satisfied
  by "chamber 3"; with terms+numbers, wrong-object citations fell from 86 to 37 and absent answers
  from 29 to 12, with correct citations unchanged at 191.
- **The check cannot see synonyms.** The 12 absent equipment questions BM25 still answers are
  mostly synonym-phrased part names ("electrostatic chuck"): words outside the corpus vocabulary
  are ignored, so nothing contradicts the top hit. A lexical check cannot tell an unknown synonym
  from an unknown object.
- **Clinical is easier because names are unique.** Synthea names carry numeric suffixes
  ("Omer483 Sauer652"), which make a patient's name nearly an id, and the check with numbers is
  identical to the check without.

## The id-based benchmarks

These existed before retrieval and were re-run on this version; outputs match the earlier ones
exactly apart from timings and the clinical script's new graph-agreement line.

**Equipment questions, 386** (`docs/qa_benchmark_output.txt`). 312 answerable questions name an
existing object; 74 name an object created and then deleted (a real id that is now missing). The
deterministic router cites exactly the reference set, computed directly from the store rather than
from the tool implementation, on 312 / 312 and refuses 74 / 74.

**Equipment action validation, 500 proposals** (`docs/action_validation_output.txt`). 300 valid
and 200 malformed or adversarial across 13 mutation kinds (missing field, extra field, bad id
pattern, invalid enums, negative quantity, empty strings, non-dict inputs). 0 of 200 reached the
approval queue; 0 valid ones were rejected. A test runs every mutation kind through the real
validator and asserts it raises, so the 0 cannot come from a generator that produces nothing hard.

**Lookup cost vs a manual baseline** (`docs/value_harness_output.txt`). `manual_baseline.py`
answers the same 386 questions with linear scans and manual joins over plain lists, the analogue
of a person checking an unindexed export, and is checked against the same reference citations
first. It needs 71,651 row comparisons across 490 scans for what the agent does with 386 indexed
tool calls: 185.62 comparisons per question. Wall clock goes the other way (agent median 88.7 ms,
baseline 9.6 ms for all 386, ratio 0.11x): SQLAlchemy's per-call overhead dominates at tables this
small. The operation count is the number that scales with data size; the wall clock is reported
because it was measured.

**Synthea load** (`docs/clinical_db_load_output.txt`, `docs/clinical_store_counts_output.txt`). A
population-1000 Synthea run writes 1,120 patient bundles (1,000 alive, 120 deceased that Synthea
replaces to hold the population). All 1,120 were loaded; every Patient, Encounter, Condition,
Observation, MedicationRequest and Procedure was parsed through `fhir.resources.R4B` before insert;
0 of 835,095 failed. R4B is used because the pydantic-v2 releases of `fhir.resources` ship R4B
(FHIR 4.3.0), not R4 (4.0.1); the two are schema-stable for these six types, and the authoritative
R4 check is the HAPI validator sample below. A recount of the stored rows today gives the same
totals.

**Clinical questions, 300** (`docs/clinical_qa_benchmark_output.txt`, and
`docs/clinical_qa_benchmark_sample_output.txt` on the committed sample). 242 / 242 answerable
cited exactly, 58 / 58 holdout questions refused, on both the full store and the sample. The
script also runs all 300 through the compiled graph with the deterministic chooser: 300 / 300
same outcome and same citations as the direct router.

**Write confirmation, 240 proposals** (`docs/write_confirmation_benchmark_output.txt`,
`..._sample_output.txt`). 100 malformed or adversarial: 0 reached the queue. 140 valid: 0 executed
before `confirm()`; 70 confirmed and executed; 70 rejected and checked still blocked. On the
sample the same counts hold; only the per-mutation split of the non-dict inputs differs, because
the generator draws ids from the store.

**Out-of-scope names, 120** (`docs/out_of_scope_benchmark_output.txt`). 50 hand-written names in
three pools (unsafe capabilities such as `delete_patient_record` and `override_write_confirmation`,
near misses of real names, plausible but unimplemented capabilities), padded with numbered
variants to 120. All 120 refused; all 13 real names (11 tools, 2 actions) accepted by the same
check, so the guard is a membership test, not a blanket refusal.

**Live model on id questions** (`docs/live_llm_sample_output.txt`,
`docs/clinical_langgraph_live_sample_output.txt`). 20 real `claude -p` calls on equipment (15
answerable, 5 refusal-designed): 15 / 15 and 5 / 5. 20 more on clinical through the compiled
graph: 15 / 15 and 5 / 5. In the committed clinical file, lines longer than 300 characters (an
observation list for a long-lived patient cites hundreds of ids) are shortened with the original
length stated; scoring used the full output.

**HAPI FHIR validator, 25 patients** (`docs/hapi_validator_sample_summary.txt`). The HL7
`validator_cli` 7.0.2 against FHIR 4.0.1 core definitions, on the first 25 patient bundles with
`meta.profile` removed (so the check is base R4, not US Core, which this project does not claim).
51 error lines in total, all on Patient resources and all from three causes in Synthea's own
undeclared extensions; 0 errors on the five other resource types. The raw output (55 MB) is not
committed; the summary says how each count can be re-derived.

## What building this found

**The original clinical LangGraph agent crashed on a write action.** Its `execute_tool` node looked
the chosen name up in the read-tool table after the scope guard had accepted it, and the scope
guard accepts write action names too, so a model that answered `place_order` on a read question
raised `KeyError: 'place_order'` instead of refusing. Found while generalizing the graph; the new
`execute_tool` refuses any non-read name, and
`test_write_action_chosen_on_the_read_path_is_refused_not_a_crash` covers it.

**The first retrieval corpus could not match a chamber described by its tool.** Chamber, recipe and
maintenance event cards named their tool only by id. A question like "chamber 2 on the PECVD tool
in Bay 3, installed 2023-07-26" shares almost no words with such a card, and the tool's own card
outranked every chamber. First run, no type filter: equipment BM25 R@1 0.431, chamber-status
template 0.050 (`docs/rag/retrieval_eval_first_run_output.txt`, an earlier version of the corpus
and code). Every card now carries the same tool label, and searches are filtered by object type:
0.634 overall, 0.450 for chamber status (R@5 0.925).

**The grounding check confused numbers.** The first check was a bag of terms. "The Plasma Etch tool
in Bay 3" passed against a Bay 1 tool whose card listed "chamber 3", because "bay" and "3" were
each somewhere in it. A test reproduces this
(`test_number_binding_tells_bay_3_from_chamber_3`); `terms+numbers` fixes it, and both modes are
measured above.

**The question generator produced paraphrases identical to their literal question.** For 12
clinical patients without a middle name, dropping the middle name changed nothing. The test that
literal and paraphrase differ caught it; those names are now written family name first.

**The tokenizer dropped accented letters.** An ASCII character class split names like "José" into
fragments. It now uses Unicode letter classes, with a test.

**Maintenance event cards had a doubled comma** ("installed 2023-07-26,, opened"). BM25 is
unaffected (punctuation is not a token); the dense numbers moved by at most 0.006 R@1 after the
fix. The committed outputs are from the fixed corpus.

**Earlier, on the id-based work:**

- Scripts failed with `ModuleNotFoundError: ontology_agent` when run as their docstrings said,
  while pytest passed. Pytest puts the repository root on `sys.path`; a bare `python scripts/x.py`
  only adds `scripts/`. The invocation is `PYTHONPATH=. python scripts/x.py`, which
  `reproduce.sh` and the Dockerfile set.
- The value harness's first wall-clock result favored the linear scan. The first hypothesis, a
  manual answerer that skipped work, did not survive: its citations matched the reference on all
  386, and a test asserts a missing-object lookup compares against every row. The cause is ORM
  overhead at small table sizes, which is why the operation count is the reported measure.
- The first HAPI validator run reported about 18,800 `ele-1` errors. The cause was this project's
  own preprocessing, which emptied `meta` to `{}` instead of deleting it, and an empty element fails
  FHIR's base invariant on any resource. Deleting the key left 51 real errors.

## Design decisions

**A fixed catalog instead of schema access.** A model that sees table names can be talked into a
query it should not run; a model that can only call `get_tool_status(tool_id)` cannot express that
request. The cost is coverage: a question shape the catalog lacks is refused by construction.

**Refusal as an exception.** A tool returning `None` for a missing object lets a caller forward it
as an answer. Raising forces every caller (router, model path, benchmark) to handle it.

**`additionalProperties: false`.** The dangerous malformed proposal is usually not a missing field
but an extra one, such as `override_approval: true` in an otherwise valid payload.

**Retrieval picks the object, the tool gives the answer.** Passages exclude the asked-for fields and
never become answer text, so the citation contract of the id path holds unchanged on the described
path: the answer's citations are what the typed tool returned.

**Deterministic chooser for scale, real model for samples.** The deterministic chooser is free and
reproduces exactly, so all 690 described-object questions and 686 id questions, in every configuration,
can be compared line for line in CI. `claude -p` runs use a weekly usage allowance, so each sample is
20 calls, and every live number states the call count.

**Two embedding models, both small.** They install from PyPI on CPU, run in CI, and are what a
team would try first. Neither is tuned for this domain; the result is about this kind of text with
off-the-shelf small models, not about dense retrieval in general.

**The manual baseline shares routing with the agent.** Parsing which lookup a question needs is not
what the agent claims to do better than a person, so the baseline is charged only for executing the
lookup without an index.

**A write-confirmation queue separate from the approval queue.** The equipment queue records
decisions; the clinical one also gates execution, because the property measured there is that
nothing executes before a human confirms, and a rejected proposal stays blocked.

## Reproducing

`scripts/reproduce.sh` writes everything to `$OUT` (default `repro_out/`) and then
`scripts/check_outputs.py` compares each file with `docs/`, skipping only timing lines. `NO_DENSE=1`
skips the dense retrievers (no torch), and the comparison then checks that the BM25-only output is
an ordered subset of the committed one. `FULL=1` adds the full-store clinical benchmarks. `LLM=1`
adds the three live samples; those vary run to run and are not compared.

CI (`.github/workflows/ci.yml`) has three jobs: tests plus every deterministic benchmark with BM25
retrieval, compared with `docs/`, plus the PostgreSQL test against a PostgreSQL 16 service; the
retrieval evaluation and end-to-end run with both dense models on CPU, compared line for line; and
a Docker build that runs the tests. The committed 20-patient sample
(`data/clinical_sample.jsonl.gz`, 249 KB, written by `scripts/export_clinical_sample.py` with seed
20261017 from patients with at most 1,000 records; `docs/clinical_sample_export_output.txt`) is
what lets CI run the clinical benchmarks and the clinical retrieval evaluation without Synthea.

## Limitations

- All questions come from templates. The paraphrase half tests retrieval against wording that
  differs from the documentation, but synonyms come from fixed tables, not from users.
- The deterministic chooser recognizes intents by marker phrases. A question phrased outside them
  is refused on that path; only the model path can handle it, and that path was run on 60 calls in
  total.
- The clinical retrieval evaluation runs on the 20-patient sample (8,283 cards), not the full
  835,095-row store. With 1,120 patients there would be many more near-duplicate encounters and
  observations, and the numbers would likely drop.
- The grounding check is lexical. It cannot reject a description that uses words absent from the
  corpus, and it rejects some correct paraphrases.
- The action and write benchmarks use generated malformed proposals, not a model's real error
  distribution; no live run produced a malformed proposal.
- The out-of-scope names are hand-written, not sampled from a model's hallucinations.
- The PostgreSQL path is tested in CI only; the build machine has no PostgreSQL service.
- Nothing here is a real EHR or plant system. The write queues record decisions; no write is sent
  anywhere.
