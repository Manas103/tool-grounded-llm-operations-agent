"""Export the committed 20-patient clinical sample from the full Synthea store.

    PYTHONPATH=. python scripts/export_clinical_sample.py

Reads the full clinical store (data/operations.db after init_clinical_db.py),
draws 20 patients with a fixed seed from those with at most 1,000 records
(so one patient with thousands of observations does not dominate the
sample), and writes every row they own to data/clinical_sample.jsonl.gz.
Rows are written in primary-key order so the file is byte-stable.
"""
from __future__ import annotations

import gzip
import json
import os
import random

from sqlalchemy import func

from ontology_agent.clinical_models import ClinicalPatient
from ontology_agent.clinical_sample import DEFAULT_SAMPLE_PATH, TABLES, row_to_dict
from ontology_agent.db import make_engine, make_session_factory

SEED = 20261017
N_PATIENTS = 20
MAX_RECORDS_PER_PATIENT = 1000


def main() -> None:
    engine = make_engine()
    session = make_session_factory(engine)()

    record_counts: dict[str, int] = {}
    for _, model in TABLES[1:]:
        for patient_id, n in session.query(model.patient_id, func.count()).group_by(model.patient_id):
            record_counts[patient_id] = record_counts.get(patient_id, 0) + n
    all_ids = sorted(pid for (pid,) in session.query(ClinicalPatient.id))
    eligible = [pid for pid in all_ids if record_counts.get(pid, 0) <= MAX_RECORDS_PER_PATIENT]
    chosen = sorted(random.Random(SEED).sample(eligible, N_PATIENTS))
    print(f"patients in store: {len(all_ids)}; eligible (<= {MAX_RECORDS_PER_PATIENT} records): "
          f"{len(eligible)}; sampled: {len(chosen)}")

    counts = {}
    os.makedirs(os.path.dirname(DEFAULT_SAMPLE_PATH), exist_ok=True)
    with gzip.GzipFile(DEFAULT_SAMPLE_PATH, "wb", mtime=0) as raw:
        for kind, model in TABLES:
            key = model.id if kind == "patient" else model.patient_id
            rows = session.query(model).filter(key.in_(chosen)).order_by(model.id).all()
            counts[kind] = len(rows)
            for row in rows:
                raw.write((json.dumps(row_to_dict(kind, row), sort_keys=True) + "\n").encode("utf-8"))
    print(f"rows written by kind: {counts}")
    print(f"total rows: {sum(counts.values())}")
    print(f"file: {os.path.relpath(DEFAULT_SAMPLE_PATH)} ({os.path.getsize(DEFAULT_SAMPLE_PATH)} bytes)")
    session.close()


if __name__ == "__main__":
    main()
