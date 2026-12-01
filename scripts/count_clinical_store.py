"""Count the rows of the full clinical store, to re-check the original load.

    PYTHONPATH=. python scripts/count_clinical_store.py

The Synthea output the store was loaded from is not committed (several GB),
so the load itself (docs/clinical_db_load_output.txt) cannot be rerun from
this repository; this script re-counts what the load left in the database.
"""
from __future__ import annotations

from ontology_agent.clinical_sample import TABLES
from ontology_agent.db import make_engine, make_session_factory


def main() -> None:
    session = make_session_factory(make_engine())()
    total = 0
    for kind, model in TABLES:
        n = session.query(model).count()
        total += n
        print(f"{kind}: {n}")
    print(f"total clinical rows: {total}")
    session.close()


if __name__ == "__main__":
    main()
