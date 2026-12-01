"""A committed 20-patient slice of the Synthea store, so the clinical domain
runs anywhere (CI, Docker) without the 1,120-patient database.

The full clinical store is built from a Synthea run that is not committed
(several GB of FHIR JSON; see DESIGN.md). `scripts/export_clinical_sample.py`
draws 20 patients with a fixed seed from that store and writes every row
they own (patient, encounters, conditions, observations, medication
requests, procedures) to `data/clinical_sample.jsonl.gz`, one JSON object
per row. `load_clinical_sample` inserts those rows unchanged into the same
`clinical_*` tables, so the tools, the question sets and the retrieval
corpus see exactly the data they would see in the full store, only less of
it.
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os

from sqlalchemy.orm import Session

from ontology_agent.clinical_models import (
    ClinicalCondition,
    ClinicalEncounter,
    ClinicalMedicationRequest,
    ClinicalObservation,
    ClinicalPatient,
    ClinicalProcedure,
)

DEFAULT_SAMPLE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "clinical_sample.jsonl.gz"
)

# Insert order respects foreign keys: patients, then encounters, then the
# record types that may point at an encounter.
TABLES: list[tuple[str, type]] = [
    ("patient", ClinicalPatient),
    ("encounter", ClinicalEncounter),
    ("condition", ClinicalCondition),
    ("observation", ClinicalObservation),
    ("medication_request", ClinicalMedicationRequest),
    ("procedure", ClinicalProcedure),
]
_MODEL_BY_KIND = dict(TABLES)


def _to_json_value(value):
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return value


def row_to_dict(kind: str, obj) -> dict:
    model = _MODEL_BY_KIND[kind]
    out = {"kind": kind}
    for column in model.__table__.columns:
        out[column.name] = _to_json_value(getattr(obj, column.name))
    return out


def _from_json_value(column, value):
    if value is None:
        return None
    python_type = column.type.python_type
    if python_type is dt.datetime:
        return dt.datetime.fromisoformat(value)
    if python_type is dt.date:
        return dt.date.fromisoformat(value)
    return value


def load_clinical_sample(session: Session, path: str = DEFAULT_SAMPLE_PATH) -> dict[str, int]:
    """Insert every row of the committed sample; returns row counts by kind."""
    rows_by_kind: dict[str, list[dict]] = {kind: [] for kind, _ in TABLES}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows_by_kind[row.pop("kind")].append(row)
    counts = {}
    for kind, model in TABLES:
        columns = {c.name: c for c in model.__table__.columns}
        objs = [
            model(**{name: _from_json_value(columns[name], value) for name, value in row.items()})
            for row in rows_by_kind[kind]
        ]
        session.add_all(objs)
        session.flush()
        counts[kind] = len(objs)
    session.commit()
    return counts


def open_clinical_session(sample: bool):
    """A session on the full clinical store (the configured database), or,
    with `sample`, on a fresh in-memory database holding the committed sample."""
    from ontology_agent.db import init_db, make_engine, make_session_factory

    if not sample:
        return make_session_factory(make_engine())()
    engine = make_engine("sqlite:///:memory:")
    init_db(engine)
    session = make_session_factory(engine)()
    load_clinical_sample(session)
    return session
