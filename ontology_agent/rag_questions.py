"""Labeled question sets for retrieval: questions that describe an object
instead of naming its id, each with its one gold passage.

For every question template the generator renders two descriptions of the
same object:

- literal: the attributes in the words the documentation passage uses
  ("the Ion Implant tool in Bay 4, installed 2019-03-02");
- paraphrase: the same attributes reworded by fixed rules written before any
  retriever was run: a synonym for the type or name from a fixed table,
  dates as "March 2, 2019", semantic tags such as "(disorder)" dropped,
  middle names dropped or, without one, family name first
  ("the ion implanter in bay 4, installed March 2, 2019").

An object is eligible only if both of its descriptions are unique among
objects of its type, checked against the store, so every answerable
question has exactly one correct passage and one correct tool call. The
gold passage id is the object id; the expected citations come from the
same reference oracle the id-based benchmarks use (`questions.py`,
`clinical_questions.py`), not from any tool.

Absent questions describe an object the store does not have, using real
vocabulary in a combination that matches nothing (a tool type in a bay
that has none, a condition a patient was never recorded with, a part name
not in the catalog). The only correct behaviour is to refuse; a retriever
still returns its nearest passage for them, which is the failure the
grounding check exists to catch.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import random
import re
from collections import Counter, defaultdict

from sqlalchemy.orm import Session

from ontology_agent import clinical_questions, questions
from ontology_agent.clinical_models import (
    ClinicalCondition,
    ClinicalEncounter,
    ClinicalMedicationRequest,
    ClinicalObservation,
    ClinicalPatient,
    ClinicalProcedure,
)
from ontology_agent.models import Chamber, MaintenanceEvent, Part, Recipe, Tool
from ontology_agent.retrieval.passages import strip_semantic_tag
from ontology_agent.retrieval.types import tokenize
from ontology_agent.seed import FAB_BAYS, MAINTENANCE_TYPES, PROCESS_STEPS, TOOL_TYPES

SEED = 20261201
ANSWERABLE_PER_TEMPLATE = 20   # objects per template; each gets a literal and a paraphrase
ABSENT_PER_TEMPLATE = 6        # 3 literal + 3 paraphrase


@dataclasses.dataclass
class DescriptiveQuestion:
    qid: str
    domain: str
    tool: str
    style: str  # literal | paraphrase
    text: str
    is_refusal: bool
    gold_id: str | None
    expected_source_object_ids: list[str]


# --------------------------------------------------------------------------
# question frames (the marker phrases in DomainSpec.descriptive_markers come
# from these) and description frames

EQUIPMENT_FRAMES = {
    "get_part_stock": "How many units of the {d} are currently in stock?",
    "get_tool_status": "What is the current status of the {d}?",
    "list_chambers_for_tool": "How many chambers are installed on the {d}?",
    "get_chamber_status": "What is the current status of {d}?",
    "list_maintenance_events_for_chamber": "How many open maintenance events does {d} currently have?",
    "get_recipe_active": "Is the {d} currently active?",
    "get_maintenance_event_status": "What is the current status of the {d}?",
    "get_maintenance_event_target": "Which tool or chamber was the {d} performed on?",
}
EQUIPMENT_DESCRIPTION_WORDS = (
    "tool in installed chamber on the recipe revision rev of maintenance event opened at"
)

CLINICAL_FRAMES = {
    "list_conditions_for_patient": "What conditions are recorded for {d}?",
    "list_encounters_for_patient": "How many encounters does {d} have on record?",
    "get_condition_detail": "What is the clinical status of {d}?",
    "get_medication_request_status": "What is the status of the {d}?",
    "get_observation_value": "What value was recorded for {d}?",
    "get_encounter_detail": "What was the reason for {d}?",
    "get_procedure_detail": "When was {d} performed?",
}
CLINICAL_DESCRIPTION_WORDS = "with onset on prescription for written encounter s"


def template_words(domain: str) -> frozenset[str]:
    """Words of the fixed question and description frames: they say what is
    asked, not which object, so the grounding check ignores them."""
    frames = EQUIPMENT_FRAMES if domain == "equipment" else CLINICAL_FRAMES
    extra = EQUIPMENT_DESCRIPTION_WORDS if domain == "equipment" else CLINICAL_DESCRIPTION_WORDS
    text = " ".join(f.replace("{d}", " ") for f in frames.values()) + " " + extra
    return frozenset(tokenize(text))


# --------------------------------------------------------------------------
# paraphrase tables (fixed; written before any retriever was run)

TOOL_TYPE_SYNONYMS = {
    "Plasma Etch": "plasma etcher",
    "PECVD Deposition": "PECVD system",
    "Chemical-Mechanical Polish": "CMP polisher",
    "Ion Implant": "ion implanter",
    "Rapid Thermal Anneal": "RTA system",
    "Wet Clean": "wet bench",
    "Physical Vapor Deposition": "PVD sputter system",
    "Diffusion Furnace": "diffusion furnace",
}
PART_SYNONYMS = {
    "O-ring Seal Kit": "kit of O-ring seals",
    "RF Match Network Module": "RF matching network",
    "Shower Head Assembly": "showerhead",
    "Susceptor": "wafer susceptor",
    "Throttle Valve Actuator": "throttle valve motor",
    "Turbo Pump Cartridge": "turbomolecular pump cartridge",
    "Chamber Liner": "chamber wall liner",
    "Edge Ring": "wafer edge ring",
    "Gas Injector Nozzle": "gas injection nozzle",
    "Heater Coil": "heating coil",
    "Pressure Gauge": "pressure sensor",
    "Leveling Sensor": "level sensor",
    "Slit Valve Door": "slit valve gate",
    "Wafer Lift Pin Set": "set of lift pins",
    "Vacuum Seal O-Ring": "vacuum o-ring",
    "Plasma Source Coil": "plasma coil",
    "Mass Flow Controller": "MFC",
    "Ion Gauge": "ionization gauge",
    "Cryopump Cold Head": "cryo pump cold head",
    "Robot End Effector": "robot blade",
    "Load Lock Door Seal": "load-lock door gasket",
    "Chiller Pump": "chiller circulation pump",
    "RF Generator Module": "RF generator",
    "Match Box Capacitor": "matchbox capacitor",
    "Endpoint Detector Window": "endpoint detection window",
    "Particle Filter": "particulate filter",
    "Exhaust Valve": "exhaust line valve",
    "Temperature Controller Board": "temperature control board",
}
PROCESS_STEP_SYNONYMS = {
    "gate etch": "gate etching",
    "spacer etch": "spacer etching",
    "contact etch": "contact etching",
    "barrier deposition": "barrier layer dep",
    "seed layer deposition": "seed dep",
    "bulk fill": "bulk metal fill",
    "planarization": "planarizing",
    "implant anneal": "post-implant anneal",
    "pre-clean": "preclean",
    "post-etch clean": "post etch cleaning",
    "diffusion drive-in": "drive-in diffusion",
    "metal liner deposition": "metal liner dep",
}
MAINTENANCE_TYPE_SYNONYMS = {
    "preventive": "planned upkeep",
    "corrective": "repair",
    "calibration": "recalibration",
    "inspection": "check-up",
}
# Parts that are not in the catalog, as (literal, paraphrase).
ABSENT_PART_NAMES = [
    ("Bellows Assembly", "bellows unit"),
    ("Wafer Chuck", "electrostatic chuck"),
    ("Quartz Window", "quartz viewport"),
    ("Pirani Gauge", "pirani vacuum gauge"),
    ("Magnetron Assembly", "magnetron"),
    ("Focus Ring", "focus ring"),
    ("Gate Valve Bonnet", "gate valve cover"),
    ("Ceramic Heater Plate", "ceramic heater"),
]
OBSERVATION_SYNONYMS = {
    "Body Height": "height",
    "Body Weight": "weight",
    "Body mass index (BMI) [Ratio]": "BMI",
    "Heart rate": "pulse",
    "Respiratory rate": "breathing rate",
    "Body temperature": "temperature",
    "Pain severity - 0-10 verbal numeric rating [Score] - Reported": "reported pain score",
    "Blood pressure panel with all children optional": "blood pressure",
    "Tobacco smoking status": "smoking status",
    "Hemoglobin A1c/Hemoglobin.total in Blood": "HbA1c",
    "Glucose [Mass/volume] in Blood": "blood glucose",
    "Body mass index (BMI) [Percentile] Per age and sex": "BMI percentile",
}
_BRACKETS = re.compile(r"\s*\[[^\]]*\]")


def long_date(value: dt.date | dt.datetime) -> str:
    return f"{value:%B} {value.day}, {value.year}"


def _clinical_display_paraphrase(display: str) -> str:
    if display in OBSERVATION_SYNONYMS:
        return OBSERVATION_SYNONYMS[display]
    return _BRACKETS.sub("", strip_semantic_tag(display)).strip().lower()


# --------------------------------------------------------------------------
# helpers


@dataclasses.dataclass
class _Candidate:
    obj_id: str
    tool_args: dict[str, str]
    literal: str
    paraphrase: str


def _unique(candidates: list[_Candidate]) -> list[_Candidate]:
    """Keep candidates whose literal and paraphrase descriptions are both
    unique among all candidates of the same object type."""
    lit = Counter(c.literal.lower() for c in candidates)
    par = Counter(c.paraphrase.lower() for c in candidates)
    return [c for c in candidates if lit[c.literal.lower()] == 1 and par[c.paraphrase.lower()] == 1]


def _questions_from(
    domain: str, tool: str, frame: str, eligible: list[_Candidate], absent: list[tuple[str, str]],
    rng: random.Random, expected_fn, session: Session, out: list[DescriptiveQuestion],
) -> None:
    chosen = rng.sample(eligible, min(ANSWERABLE_PER_TEMPLATE, len(eligible)))
    for c in chosen:
        expected = expected_fn(tool, c.tool_args, session)
        for style, desc in (("literal", c.literal), ("paraphrase", c.paraphrase)):
            out.append(DescriptiveQuestion(
                "", domain, tool, style, frame.format(d=desc), False, c.obj_id, expected,
            ))
    for i, (lit, par) in enumerate(absent[:ABSENT_PER_TEMPLATE]):
        style, desc = ("literal", lit) if i % 2 == 0 else ("paraphrase", par)
        out.append(DescriptiveQuestion("", domain, tool, style, frame.format(d=desc), True, None, []))


def _number(qs: list[DescriptiveQuestion], prefix: str) -> list[DescriptiveQuestion]:
    for i, q in enumerate(qs, 1):
        q.qid = f"{prefix}-{i:04d}"
    return qs


# --------------------------------------------------------------------------
# equipment


def build_equipment_questions(session: Session, seed: int = SEED) -> list[DescriptiveQuestion]:
    rng = random.Random(seed)
    tools = session.query(Tool).order_by(Tool.id).all()
    chambers = session.query(Chamber).order_by(Chamber.id).all()
    recipes = session.query(Recipe).order_by(Recipe.id).all()
    parts = session.query(Part).order_by(Part.id).all()
    events = session.query(MaintenanceEvent).order_by(MaintenanceEvent.id).all()
    tool_by_id = {t.id: t for t in tools}
    chamber_by_id = {c.id: c for c in chambers}

    type_bay_counts = Counter((t.tool_type, t.fab_bay) for t in tools)

    def tool_desc(t: Tool) -> tuple[str, str]:
        lit = f"{t.tool_type} tool in {t.fab_bay}"
        par = f"{TOOL_TYPE_SYNONYMS[t.tool_type]} in {t.fab_bay.lower()}"
        if type_bay_counts[(t.tool_type, t.fab_bay)] > 1:
            lit += f", installed {t.install_date.isoformat()}"
            par += f", installed {long_date(t.install_date)}"
        return lit, par

    def chamber_desc(c: Chamber) -> tuple[str, str]:
        lit, par = tool_desc(tool_by_id[c.tool_id])
        return f"chamber {c.chamber_number} on the {lit}", f"chamber {c.chamber_number} on the {par}"

    day_counts = Counter((e.maintenance_type, e.opened_at.date()) for e in events)

    def event_desc(e: MaintenanceEvent) -> tuple[str, str]:
        lit = f"{e.maintenance_type} maintenance event opened {e.opened_at.date().isoformat()}"
        par = f"{MAINTENANCE_TYPE_SYNONYMS[e.maintenance_type]} maintenance event opened " \
              f"{long_date(e.opened_at)}"
        if day_counts[(e.maintenance_type, e.opened_at.date())] > 1:
            lit += f" at {e.opened_at:%H:%M}"
            par += f" at {e.opened_at.hour}:{e.opened_at:%M}"
        return lit, par

    part_c = _unique([_Candidate(p.id, {"part_id": p.id}, p.name, PART_SYNONYMS[p.name]) for p in parts])
    tool_c = _unique([_Candidate(t.id, {"tool_id": t.id}, *tool_desc(t)) for t in tools])
    chamber_c = _unique([_Candidate(c.id, {"chamber_id": c.id}, *chamber_desc(c)) for c in chambers])
    recipe_c = []
    for r in recipes:
        c = chamber_by_id[r.chamber_id]
        t_lit, t_par = tool_desc(tool_by_id[c.tool_id])
        recipe_c.append(_Candidate(
            r.id, {"recipe_id": r.id},
            f"{r.process_step} recipe, revision {r.revision}, on chamber {c.chamber_number} of the {t_lit}",
            f"{PROCESS_STEP_SYNONYMS[r.process_step]} recipe, rev {r.revision}, on chamber "
            f"{c.chamber_number} of the {t_par}",
        ))
    recipe_c = _unique(recipe_c)
    event_c = _unique([_Candidate(e.id, {"maintenance_event_id": e.id}, *event_desc(e)) for e in events])

    # absent descriptions
    absent_parts = [(lit, par) for lit, par in ABSENT_PART_NAMES]
    rng_abs = random.Random(seed + 1)
    present_pairs = set(type_bay_counts)
    absent_pairs = sorted(
        (tt, bay) for tt in TOOL_TYPES for bay in FAB_BAYS if (tt, bay) not in present_pairs
    )
    absent_tools = [
        (f"{tt} tool in {bay}", f"{TOOL_TYPE_SYNONYMS[tt]} in {bay.lower()}")
        for tt, bay in rng_abs.sample(absent_pairs, min(len(absent_pairs), 12))
    ]
    chambers_per_tool = Counter(c.tool_id for c in chambers)
    absent_chambers = []
    for t in rng_abs.sample(tools, 12):
        lit, par = tool_desc(t)
        n = chambers_per_tool[t.id] + 1
        absent_chambers.append((f"chamber {n} on the {lit}", f"chamber {n} on the {par}"))
    step_revs_by_chamber = defaultdict(set)
    for r in recipes:
        step_revs_by_chamber[r.chamber_id].add((r.process_step, r.revision))
    all_step_revs = sorted({(r.process_step, r.revision) for r in recipes})
    absent_recipes = []
    for c in rng_abs.sample(chambers, 12):
        options = [sr for sr in all_step_revs if sr not in step_revs_by_chamber[c.id]]
        step, rev = rng_abs.choice(options)
        t_lit, t_par = tool_desc(tool_by_id[c.tool_id])
        absent_recipes.append((
            f"{step} recipe, revision {rev}, on chamber {c.chamber_number} of the {t_lit}",
            f"{PROCESS_STEP_SYNONYMS[step]} recipe, rev {rev}, on chamber {c.chamber_number} of the {t_par}",
        ))
    first_day = min(e.opened_at.date() for e in events)
    last_day = max(e.opened_at.date() for e in events)
    empty_days = []
    day = first_day
    while day <= last_day:
        for mtype in MAINTENANCE_TYPES:
            if (mtype, day) not in day_counts:
                empty_days.append((mtype, day))
        day += dt.timedelta(days=1)
    absent_events = [
        (f"{m} maintenance event opened {d.isoformat()}",
         f"{MAINTENANCE_TYPE_SYNONYMS[m]} maintenance event opened {long_date(d)}")
        for m, d in rng_abs.sample(empty_days, 12)
    ]

    plan = [
        ("get_part_stock", part_c, absent_parts),
        ("get_tool_status", tool_c, absent_tools[:6]),
        ("list_chambers_for_tool", tool_c, absent_tools[6:]),
        ("get_chamber_status", chamber_c, absent_chambers[:6]),
        ("list_maintenance_events_for_chamber", chamber_c, absent_chambers[6:]),
        ("get_recipe_active", recipe_c, absent_recipes),
        ("get_maintenance_event_status", event_c, absent_events[:6]),
        ("get_maintenance_event_target", event_c, absent_events[6:]),
    ]
    out: list[DescriptiveQuestion] = []
    for tool, eligible, absent in plan:
        _questions_from("equipment", tool, EQUIPMENT_FRAMES[tool], eligible, absent, rng,
                        questions._expected_sources, session, out)
    return _number(out, "EQ-D")


# --------------------------------------------------------------------------
# clinical


def build_clinical_questions(session: Session, seed: int = SEED) -> list[DescriptiveQuestion]:
    rng = random.Random(seed + 10)
    patients = session.query(ClinicalPatient).order_by(ClinicalPatient.id).all()

    def names(p: ClinicalPatient) -> tuple[str, str]:
        """(literal, paraphrase): the paraphrase drops middle names, or, for a
        patient with none, puts the family name first."""
        given = p.given_name.split()
        literal = f"{p.given_name} {p.family_name}"
        if len(given) > 1:
            return literal, f"{given[0]} {p.family_name}"
        return literal, f"{p.family_name}, {given[0]}"

    name_by_id = {p.id: names(p) for p in patients}
    patient_c = _unique([_Candidate(p.id, {"patient_id": p.id}, *names(p)) for p in patients])

    def dated(model, arg: str, display_attr: str, date_attr: str, lit_fmt: str, par_fmt: str):
        rows = session.query(model).order_by(model.id).all()
        cands = []
        for r in rows:
            when = getattr(r, date_attr)
            if when is None or getattr(r, display_attr) is None:
                continue
            lit_name, par_name = name_by_id[r.patient_id]
            display = getattr(r, display_attr)
            cands.append(_Candidate(
                r.id, {arg: r.id},
                lit_fmt.format(n=lit_name, x=display, t=when.date().isoformat()),
                par_fmt.format(n=par_name, x=_clinical_display_paraphrase(display), t=long_date(when)),
            ))
        return rows, _unique(cands)

    cond_fmt = ("{n}'s {x} with onset on {t}", "{n}'s {x} with onset on {t}")
    med_fmt = ("{x} prescription for {n} written on {t}", "{x} prescription for {n} written on {t}")
    obs_fmt = ("{n}'s {x} on {t}", "{n}'s {x} on {t}")
    enc_fmt = ("{n}'s {x} encounter on {t}", "{n}'s {x} encounter on {t}")
    conditions, cond_c = dated(ClinicalCondition, "condition_id", "code_display", "onset_date", *cond_fmt)
    meds, med_c = dated(ClinicalMedicationRequest, "medication_request_id", "medication_display",
                        "authored_on", *med_fmt)
    observations, obs_c = dated(ClinicalObservation, "observation_id", "code_display",
                                "effective_date", *obs_fmt)
    encounters, enc_c = dated(ClinicalEncounter, "encounter_id", "type_display", "period_start", *enc_fmt)
    procedures = session.query(ClinicalProcedure).order_by(ClinicalProcedure.id).all()
    proc_c = _unique([
        _Candidate(pr.id, {"procedure_id": pr.id},
                   f"{name_by_id[pr.patient_id][0]}'s {pr.code_display}",
                   f"{name_by_id[pr.patient_id][1]}'s {_clinical_display_paraphrase(pr.code_display)}")
        for pr in procedures
    ])

    # absent: real vocabulary, combinations the sample does not contain
    rng_abs = random.Random(seed + 11)
    existing_names = {names(p)[0].lower() for p in patients} | {names(p)[1].lower() for p in patients}
    absent_patients = []
    while len(absent_patients) < 12:
        a, b = rng_abs.sample(patients, 2)
        lit = f"{a.given_name} {b.family_name}"
        par = f"{a.given_name.split()[0]} {b.family_name}" if len(a.given_name.split()) > 1             else f"{b.family_name}, {a.given_name}"
        if lit.lower() not in existing_names and par.lower() not in existing_names:
            absent_patients.append((lit, par))

    def absent_records(rows, display_attr, date_attr, fmt, n=ABSENT_PER_TEMPLATE):
        displays_by_patient = defaultdict(set)
        for r in rows:
            displays_by_patient[r.patient_id].add(getattr(r, display_attr))
        all_displays = sorted({getattr(r, display_attr) for r in rows} - {None})
        dates = sorted(getattr(r, date_attr) for r in rows if date_attr and getattr(r, date_attr))
        out = []
        while len(out) < n:
            p = rng_abs.choice(patients)
            display = rng_abs.choice(all_displays)
            if display in displays_by_patient[p.id]:
                continue
            lit_name, par_name = names(p)
            if date_attr:
                when = rng_abs.choice(dates)
                out.append((fmt[0].format(n=lit_name, x=display, t=when.date().isoformat()),
                            fmt[1].format(n=par_name, x=_clinical_display_paraphrase(display),
                                          t=long_date(when))))
            else:
                out.append((f"{lit_name}'s {display}",
                            f"{par_name}'s {_clinical_display_paraphrase(display)}"))
        return out

    plan = [
        ("list_conditions_for_patient", patient_c, absent_patients[:6]),
        ("list_encounters_for_patient", patient_c, absent_patients[6:]),
        ("get_condition_detail", cond_c, absent_records(conditions, "code_display", "onset_date", cond_fmt)),
        ("get_medication_request_status", med_c,
         absent_records(meds, "medication_display", "authored_on", med_fmt)),
        ("get_observation_value", obs_c,
         absent_records(observations, "code_display", "effective_date", obs_fmt)),
        ("get_encounter_detail", enc_c, absent_records(encounters, "type_display", "period_start", enc_fmt)),
        ("get_procedure_detail", proc_c, absent_records(procedures, "code_display", None, None)),
    ]
    out: list[DescriptiveQuestion] = []
    for tool, eligible, absent in plan:
        _questions_from("clinical", tool, CLINICAL_FRAMES[tool], eligible, absent, rng,
                        clinical_questions._expected_sources, session, out)
    return _number(out, "CL-D")
