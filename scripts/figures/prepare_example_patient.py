"""Extract the example patient that the figures draw, using the package's own pipeline.

The patient is synthetic. They come from a 1,000-patient Synthea cohort (see docs/setup/) and were
picked because all three of their kidney-disease diagnoses (stages 1, 2 and 3) fall inside the ten
years that Synthea records in full. No real person's data is involved.

Synthea also writes yearly quality-of-life scores (QALY, DALY, QOLS) next to the laboratory results.
They are bookkeeping of the simulator, not clinical codes, so they are left out.

Usage: python scripts/figures/prepare_example_patient.py --data <path to the Synthea CSV folder>
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from ehrsequencing.data import SyntheaAdapter, VisitGrouper

PATIENT = "2c412613-8446-c2e9-796a-a28e7a65feff"
NOT_CLINICAL = {"QALY", "DALY", "QOLS"}
EGFR = "33914-3"
CKD = {"431855005": 1, "431856006": 2, "433144002": 3}
OUT = Path(__file__).with_name("example_patient.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with conditions.csv, observations.csv, ...")
    adapter = SyntheaAdapter(ap.parse_args().data)

    person = adapter.load_patients([PATIENT])[0]
    events = [e for e in adapter.load_events([PATIENT]) if e.code not in NOT_CLINICAL and e.timestamp.year >= 2016]
    visits = VisitGrouper(strategy="hybrid").group_by_patient(events)[PATIENT]

    first = {}                                        # each code once, with the visit it first appears in
    for k, v in enumerate(visits):
        for kind, codes in v.codes_by_type.items():
            for c in codes:
                first.setdefault(c, {"code": c, "type": kind, "visit": k})
    data = {
        "source": "Synthea (synthetic patient)",
        "birth_year": person.birth_date.year,
        "rows": len(events),
        "rows_by_type": Counter(e.code_type for e in events),
        "distinct_codes": len(first),
        "visits": [{"date": v.timestamp.date().isoformat(), "codes": {t: len(c) for t, c in v.codes_by_type.items()}} for v in visits],
        "egfr": [[e.timestamp.date().isoformat(), e.value] for e in events if e.code == EGFR],
        "ckd": [[e.timestamp.date().isoformat(), CKD[e.code]] for e in events if e.code in CKD],
        "codes": list(first.values()),
    }
    OUT.write_text(json.dumps(data, indent=1))
    print(OUT, {k: data[k] for k in ("rows", "rows_by_type", "distinct_codes", "ckd")}, "visits:", len(visits))


if __name__ == "__main__":
    main()
