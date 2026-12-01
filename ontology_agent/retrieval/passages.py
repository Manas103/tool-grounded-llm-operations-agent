"""Object documentation passages: one short, plain-text card per object.

A card holds the attributes a person would use to describe an object
(type, location, parent, name, dates, codes) and the ids of the objects it
relates to. It deliberately leaves out the fields the question sets ask
about (status, stock, active flag, measured values, clinical or medication
status, encounter reason, procedure date), so a retrieved card can tell the
agent which object a question means but cannot answer the question: the
answer has to come from a typed tool, which is what gets cited.

Cards are rendered from the typed store, never written by hand, so they
change when the data changes.
"""
from __future__ import annotations

import re
from collections import defaultdict

from sqlalchemy.orm import Session

from ontology_agent.clinical_models import (
    ClinicalCondition,
    ClinicalEncounter,
    ClinicalMedicationRequest,
    ClinicalObservation,
    ClinicalPatient,
    ClinicalProcedure,
)
from ontology_agent.models import Chamber, MaintenanceEvent, Part, Recipe, Tool
from ontology_agent.retrieval.types import Passage

EQUIPMENT = "equipment"
CLINICAL = "clinical"


def tool_label(tool: Tool) -> str:
    """How every card describes a tool, its own card and its children's alike,
    so a description of a chamber by its tool matches the chamber's card."""
    return f"a {tool.tool_type} tool in {tool.fab_bay}, installed {tool.install_date.isoformat()}"


def chamber_type_label(chamber_type: str) -> str:
    return chamber_type.replace("_", " ")


def equipment_passages(session: Session) -> list[Passage]:
    tools = session.query(Tool).order_by(Tool.id).all()
    chambers = session.query(Chamber).order_by(Chamber.id).all()
    recipes = session.query(Recipe).order_by(Recipe.id).all()
    parts = session.query(Part).order_by(Part.id).all()
    events = session.query(MaintenanceEvent).order_by(MaintenanceEvent.id).all()
    tool_by_id = {t.id: t for t in tools}
    chamber_by_id = {c.id: c for c in chambers}
    part_by_id = {p.id: p for p in parts}
    chambers_by_tool = defaultdict(list)
    for c in chambers:
        chambers_by_tool[c.tool_id].append(c)
    recipes_by_chamber = defaultdict(list)
    for r in recipes:
        recipes_by_chamber[r.chamber_id].append(r)

    out: list[Passage] = []
    for t in tools:
        chamber_list = "; ".join(
            f"{c.id} (chamber {c.chamber_number}, {chamber_type_label(c.chamber_type)})"
            for c in chambers_by_tool[t.id]
        )
        out.append(Passage(t.id, EQUIPMENT, "tool", (
            f"Tool {t.id}, {t.name}: {tool_label(t)}. Chambers: {chamber_list or 'none'}."
        )))
    for c in chambers:
        t = tool_by_id[c.tool_id]
        recipe_list = "; ".join(
            f"{r.id} ({r.process_step}, revision {r.revision})" for r in recipes_by_chamber[c.id]
        )
        out.append(Passage(c.id, EQUIPMENT, "chamber", (
            f"Chamber {c.id}: chamber {c.chamber_number} of tool {t.id}, {tool_label(t)}. "
            f"A {chamber_type_label(c.chamber_type)} chamber. Recipes: {recipe_list or 'none'}."
        )))
    for r in recipes:
        c = chamber_by_id[r.chamber_id]
        t = tool_by_id[c.tool_id]
        consumable = (
            f"Primary consumable: {part_by_id[r.primary_part_id].name} ({r.primary_part_id})."
            if r.primary_part_id else "No primary consumable."
        )
        out.append(Passage(r.id, EQUIPMENT, "recipe", (
            f"Recipe {r.id}, {r.name}: {r.process_step}, revision {r.revision}, runs on chamber "
            f"{c.chamber_number} ({c.id}) of tool {t.id}, {tool_label(t)}. {consumable}"
        )))
    for p in parts:
        out.append(Passage(p.id, EQUIPMENT, "part", (
            f"Part {p.id}: {p.name}, SKU {p.sku}, unit cost {float(p.unit_cost):.2f}, "
            f"{'consumable' if p.is_consumable else 'non-consumable spare'}."
        )))
    for e in events:
        if e.chamber_id is not None:
            c = chamber_by_id[e.chamber_id]
            t = tool_by_id[c.tool_id]
            target = f"chamber {c.chamber_number} ({c.id}) of tool {t.id}, {tool_label(t)}"
        else:
            t = tool_by_id[e.tool_id]
            target = f"tool {t.id}, {tool_label(t)}"
        used = "; ".join(
            f"{part_by_id[u.part_id].name} ({u.part_id}) x{u.qty_used}"
            for u in sorted(e.parts_used, key=lambda u: u.part_id)
        )
        out.append(Passage(e.id, EQUIPMENT, "maintenance_event", (
            f"Maintenance event {e.id}: {e.maintenance_type} maintenance on {target}, opened "
            f"{e.opened_at:%Y-%m-%d %H:%M}. {e.description} Parts used: {used or 'none'}."
        )))
    return out


def patient_name(p: ClinicalPatient) -> str:
    return f"{p.given_name} {p.family_name}"


def _day(value) -> str:
    return value.strftime("%Y-%m-%d") if value is not None else "unknown date"


def _code(code: str | None) -> str:
    return f" (code {code})" if code else ""


def clinical_passages(session: Session) -> list[Passage]:
    patients = session.query(ClinicalPatient).order_by(ClinicalPatient.id).all()
    name_by_id = {p.id: patient_name(p) for p in patients}
    out: list[Passage] = []
    for p in patients:
        out.append(Passage(p.id, CLINICAL, "patient", (
            f"Patient {p.id}: {patient_name(p)}, {p.gender}, born {_day(p.birth_date)}, "
            f"race {p.race or 'unrecorded'}, ethnicity {p.ethnicity or 'unrecorded'}."
        )))
    for e in session.query(ClinicalEncounter).order_by(ClinicalEncounter.id):
        out.append(Passage(e.id, CLINICAL, "encounter", (
            f"Encounter {e.id}: {e.type_display or 'encounter'} ({e.class_code}) for patient "
            f"{name_by_id[e.patient_id]} ({e.patient_id}), started {_day(e.period_start)}."
        )))
    for c in session.query(ClinicalCondition).order_by(ClinicalCondition.id):
        out.append(Passage(c.id, CLINICAL, "condition", (
            f"Condition {c.id}: {c.code_display}{_code(c.code)} for patient "
            f"{name_by_id[c.patient_id]} ({c.patient_id}), onset {_day(c.onset_date)}."
        )))
    for o in session.query(ClinicalObservation).order_by(ClinicalObservation.id):
        out.append(Passage(o.id, CLINICAL, "observation", (
            f"Observation {o.id}: {o.code_display}{_code(o.code)} for patient "
            f"{name_by_id[o.patient_id]} ({o.patient_id}), recorded {_day(o.effective_date)}."
        )))
    for m in session.query(ClinicalMedicationRequest).order_by(ClinicalMedicationRequest.id):
        out.append(Passage(m.id, CLINICAL, "medication_request", (
            f"Medication request {m.id}: {m.medication_display}{_code(m.medication_code)} "
            f"prescribed for patient {name_by_id[m.patient_id]} ({m.patient_id}), written "
            f"{_day(m.authored_on)}."
        )))
    for pr in session.query(ClinicalProcedure).order_by(ClinicalProcedure.id):
        out.append(Passage(pr.id, CLINICAL, "procedure", (
            f"Procedure {pr.id}: {pr.code_display}{_code(pr.code)} for patient "
            f"{name_by_id[pr.patient_id]} ({pr.patient_id})."
        )))
    return out


_SEMANTIC_TAG = re.compile(r"\s*\((disorder|finding|procedure|situation|regime/therapy|"
                           r"observable entity|morphologic abnormality|person|qualifier value|"
                           r"environment|record artifact|substance|event)\)\s*$")


def strip_semantic_tag(display: str) -> str:
    """'Asthma (disorder)' -> 'Asthma'."""
    return _SEMANTIC_TAG.sub("", display)
