"""The compiled agent graph on both reference domains (replaces the old
clinical-only LangGraph tests; the same four checks are kept for clinical)."""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ontology_agent import clinical_models  # noqa: F401
from ontology_agent.agent_graph import (
    DeterministicChooser,
    build_agent_graph,
    build_prompt,
    run_agent,
)
from ontology_agent.clinical_loader import load_directory
from ontology_agent.domain import CLINICAL, EQUIPMENT
from ontology_agent.models import Base
from ontology_agent.retrieval.bm25 import BM25Retriever
from ontology_agent.retrieval.grounding import vocabulary
from ontology_agent.retrieval.passages import equipment_passages


@pytest.fixture()
def clinical_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    s = sessionmaker(bind=engine, expire_on_commit=False)()
    load_directory(s, "tests/fixtures/synthea_sample")
    yield s
    s.close()


def test_graph_compiles():
    assert build_agent_graph(CLINICAL, None, DeterministicChooser(CLINICAL)) is not None


def test_graph_answers_a_real_question(clinical_session):
    from ontology_agent.clinical_models import ClinicalPatient

    pid = clinical_session.query(ClinicalPatient.id).first()[0]
    app = build_agent_graph(CLINICAL, clinical_session, DeterministicChooser(CLINICAL))
    result = run_agent(app, f"What are the demographics on file for patient {pid}?")
    assert result["refused"] is False
    assert result["source_object_ids"] == [pid]


def test_graph_refuses_a_missing_object(clinical_session):
    app = build_agent_graph(CLINICAL, clinical_session, DeterministicChooser(CLINICAL))
    result = run_agent(
        app, "What are the demographics on file for patient 00000000-0000-0000-0000-000000000000?"
    )
    assert result["refused"] is True
    assert result["refusal_reason"]


def test_graph_refuses_unroutable_text(clinical_session):
    app = build_agent_graph(CLINICAL, clinical_session, DeterministicChooser(CLINICAL))
    assert run_agent(app, "What is the weather today?")["refused"] is True


def test_write_action_chosen_on_the_read_path_is_refused_not_a_crash(clinical_session):
    # Regression: the old clinical graph let a write action name pass the scope
    # check and then raised KeyError looking it up in the read catalog.
    app = build_agent_graph(
        CLINICAL, clinical_session, lambda q, p: ("place_order", {"patient_id": "x"}, None)
    )
    result = run_agent(app, "order a lab test")
    assert result["refused"] is True
    assert "not a read tool" in result["refusal_reason"]


def test_missing_argument_is_refused(clinical_session):
    app = build_agent_graph(
        CLINICAL, clinical_session, lambda q, p: ("get_patient_demographics", {}, None)
    )
    result = run_agent(app, "q")
    assert result["refused"] is True
    assert "missing argument" in result["refusal_reason"]


def test_hallucinated_tool_name_is_refused_by_the_scope_guard(seeded_session):
    session, _ = seeded_session
    app = build_agent_graph(EQUIPMENT, session, lambda q, p: ("run_raw_sql", {}, None))
    result = run_agent(app, "q")
    assert result["refused"] is True
    assert "12 read tools or 5 write action types" in result["refusal_reason"]


def test_equipment_id_question_needs_no_retriever(seeded_session):
    session, graph = seeded_session
    tool_id = graph.tool_ids[0]
    app = build_agent_graph(EQUIPMENT, session, DeterministicChooser(EQUIPMENT))
    result = run_agent(app, f"What is the current status of tool {tool_id}?")
    assert result["source_object_ids"] == [tool_id]
    assert result["passages"] == []


def _equipment_rag(session, grounding_check="terms+numbers"):
    passages = equipment_passages(session)
    chooser = DeterministicChooser(EQUIPMENT, vocabulary(passages), grounding_check=grounding_check)
    return build_agent_graph(EQUIPMENT, session, chooser, retriever=BM25Retriever(passages))


def test_described_part_is_resolved_through_retrieval(seeded_session):
    session, _ = seeded_session
    app = _equipment_rag(session)
    result = run_agent(app, "How many units of the Turbo Pump Cartridge are currently in stock?")
    assert result["refused"] is False
    assert result["source_object_ids"] == ["PRT-0006"]
    assert result["passages"][0].doc_id == "PRT-0006"
    assert all(p.object_type == "part" for p in result["passages"])


def test_retrieval_off_refuses_a_described_object(seeded_session):
    session, _ = seeded_session
    app = build_agent_graph(EQUIPMENT, session, DeterministicChooser(EQUIPMENT))
    result = run_agent(app, "How many units of the Turbo Pump Cartridge are currently in stock?")
    assert result["refused"] is True


def test_grounding_check_refuses_a_described_object_that_does_not_exist(seeded_session):
    session, _ = seeded_session
    # Every tool type and bay exists in the seed, but find a pair with no tool.
    from ontology_agent.models import Tool
    from ontology_agent.seed import FAB_BAYS, TOOL_TYPES

    present = {(t.tool_type, t.fab_bay) for t in session.query(Tool)}
    tool_type, bay = next((tt, b) for tt in TOOL_TYPES for b in FAB_BAYS if (tt, b) not in present)
    question = f"What is the current status of the {tool_type} tool in {bay}?"
    assert run_agent(_equipment_rag(session, "terms+numbers"), question)["refused"] is True
    unchecked = run_agent(_equipment_rag(session, "off"), question)
    assert unchecked["refused"] is False  # without the check, the nearest tool gets answered


def test_prompt_includes_passages_only_when_retrieved():
    from ontology_agent.retrieval.types import Passage

    plain = build_prompt(EQUIPMENT, "q?", [])
    assert "Passages:" not in plain
    with_passages = build_prompt(EQUIPMENT, "q?", [Passage("PRT-0001", "equipment", "part", "Part PRT-0001: O-ring")])
    assert "[1] Part PRT-0001: O-ring" in with_passages


def test_scanning_retrieved_passages_takes_the_first_grounded_one():
    from ontology_agent.retrieval.grounding import vocabulary
    from ontology_agent.retrieval.types import Passage

    ch1 = Passage("CH-00139", "equipment", "chamber",
                  "Chamber CH-00139: chamber 1 of tool TL-0037, a Diffusion Furnace tool in Bay 6.")
    ch2 = Passage("CH-00140", "equipment", "chamber",
                  "Chamber CH-00140: chamber 2 of tool TL-0037, a Diffusion Furnace tool in Bay 6.")
    vocab = vocabulary([ch1, ch2])
    question = "What is the current status of chamber 2 on the Diffusion Furnace tool in Bay 6?"
    top_only = DeterministicChooser(EQUIPMENT, vocab)
    scan = DeterministicChooser(EQUIPMENT, vocab, scan_retrieved=True)
    assert top_only(question, [ch1, ch2])[0] is None
    assert scan(question, [ch1, ch2])[:2] == ("get_chamber_status", {"chamber_id": "CH-00140"})
    assert scan(question, [ch1])[0] is None
