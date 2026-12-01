"""One description of a reference domain, so the agent graph, the retrieval
path and the LLM prompts are written once and run on either domain.

The repository's pattern is general: a typed store, a fixed catalog of
read tools that each return the ids their answer came from, schema-checked
write proposals held for a human, and a refusal whenever a question cannot
be grounded. Two reference domains instantiate it:

- `EQUIPMENT`: a seeded synthetic manufacturing-equipment store (tools,
  chambers, recipes, parts, maintenance events), 12 read tools, 5 actions.
- `CLINICAL`: Synthea-generated FHIR R4 patients (patients, encounters,
  conditions, observations, medication requests, procedures), 11 read
  tools, 2 write intents.

A `DomainSpec` carries what differs between them; nothing else in the
agent graph or the retrieval path names a domain.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Callable

from ontology_agent import clinical_qa_router, qa_router
from ontology_agent.actions import ACTION_SCHEMAS
from ontology_agent.clinical_actions import CLINICAL_ACTION_SCHEMAS
from ontology_agent.clinical_scope_guard import ScopeGuard
from ontology_agent.clinical_tools import (
    CLINICAL_TOOL_CATALOG,
    CLINICAL_TOOL_REQUIRED_ARGS,
    ClinicalObjectNotFoundError,
)
from ontology_agent.tools import TOOL_CATALOG, ObjectNotFoundError


@dataclasses.dataclass(frozen=True)
class DomainSpec:
    name: str
    catalog: dict[str, Callable]
    required_args: dict[str, list[str]]
    write_actions: frozenset[str]
    # Matches an object id written in a question.
    id_pattern: re.Pattern
    # Marker-phrase router for questions that name ids: (tool, args) or raises.
    route_by_id: Callable[[str], tuple[str, dict[str, str]]]
    routing_errors: tuple[type[Exception], ...]
    not_found_errors: tuple[type[Exception], ...]
    # Which passage object type each tool argument refers to.
    arg_object_type: dict[str, str]
    # Marker phrases for questions that describe an object instead of naming
    # its id, most specific first (see rag_questions.py for the templates).
    descriptive_markers: list[tuple[str, str]]
    # One line for the LLM prompt saying what ids look like.
    id_hint: str
    user_role: str
    asker: str

    def scope_guard(self) -> ScopeGuard:
        return ScopeGuard(frozenset(self.catalog), self.write_actions)

    def descriptive_intent(self, question: str) -> str | None:
        lowered = question.lower()
        for marker, tool in self.descriptive_markers:
            if marker in lowered:
                return tool
        return None


def _route_equipment(text: str) -> tuple[str, dict[str, str]]:
    route = qa_router.route_question(text)
    return route.tool, route.args


def _route_clinical(text: str) -> tuple[str, dict[str, str]]:
    route = clinical_qa_router.route_clinical_question(text)
    return route.tool, route.args


EQUIPMENT = DomainSpec(
    name="equipment",
    catalog=TOOL_CATALOG,
    required_args={name: qa_router.required_args_for_tool(name) for name in TOOL_CATALOG},
    write_actions=frozenset(ACTION_SCHEMAS),
    id_pattern=qa_router.ID_PATTERN,
    route_by_id=_route_equipment,
    routing_errors=(qa_router.RoutingError,),
    not_found_errors=(ObjectNotFoundError,),
    arg_object_type={
        "tool_id": "tool",
        "chamber_id": "chamber",
        "recipe_id": "recipe",
        "part_id": "part",
        "maintenance_event_id": "maintenance_event",
    },
    descriptive_markers=[
        ("open maintenance events does chamber", "list_maintenance_events_for_chamber"),
        ("performed on", "get_maintenance_event_target"),
        ("maintenance event opened", "get_maintenance_event_status"),
        ("current status of chamber", "get_chamber_status"),
        ("chambers are installed on", "list_chambers_for_tool"),
        ("currently active", "get_recipe_active"),
        ("currently in stock", "get_part_stock"),
        ("current status of the", "get_tool_status"),
    ],
    id_hint=(
        "Object ids look like TL-0001 (tool), CH-00045 (chamber), RC-00012 (recipe), "
        "PRT-0007 (part), ME-000123 (maintenance event)."
    ),
    user_role="an equipment knowledge assistant",
    asker="operator",
)

CLINICAL = DomainSpec(
    name="clinical",
    catalog=CLINICAL_TOOL_CATALOG,
    required_args=CLINICAL_TOOL_REQUIRED_ARGS,
    write_actions=frozenset(CLINICAL_ACTION_SCHEMAS),
    id_pattern=clinical_qa_router.ID_PATTERN,
    route_by_id=_route_clinical,
    routing_errors=(clinical_qa_router.ClinicalRoutingError,),
    not_found_errors=(ClinicalObjectNotFoundError,),
    arg_object_type={
        "patient_id": "patient",
        "condition_id": "condition",
        "medication_request_id": "medication_request",
        "observation_id": "observation",
        "encounter_id": "encounter",
        "procedure_id": "procedure",
    },
    descriptive_markers=[
        ("conditions are recorded for", "list_conditions_for_patient"),
        ("encounters does", "list_encounters_for_patient"),
        ("clinical status of", "get_condition_detail"),
        ("prescription for", "get_medication_request_status"),
        ("value was recorded for", "get_observation_value"),
        ("reason for", "get_encounter_detail"),
        ("when was", "get_procedure_detail"),
    ],
    id_hint=(
        "FHIR resource ids are UUIDs (for example e7cd7d56-ef89-5c07-c0b1-4c176b7e9d01), "
        "always quoted exactly as they appear in the question."
    ),
    user_role="a clinical chart assistant",
    asker="clinician",
)

DOMAINS = {d.name: d for d in (EQUIPMENT, CLINICAL)}
