"""
Convert a Synthea CSV folder into a MEDS dataset.

MEDS (Medical Event Data Standard) is the format published EHR models and benchmarks read, and the format the
MIMIC-IV converters produce. Writing Synthea as MEDS lets every downstream step read one format, so the same
code runs on Synthea now and on MIMIC-IV later. The result is read back with
``ehrsequencing.data.MEDSAdapter``, which returns the same patients and events as ``SyntheaAdapter``.

Usage:
    python scripts/data/synthea_to_meds.py --synthea-dir /path/to/synthea/csv --output-dir /path/to/meds

Loading Synthea's CSV files is the slow step (about 11 seconds for the 1.25 million rows of 1,151 patients,
so roughly 15 to 20 minutes and several GB of memory for 100,000); run large cohorts on the pod.
"""

import argparse
import logging

from ehrsequencing.data import SyntheaAdapter, write_meds

NOT_CLINICAL = {'QALY', 'DALY', 'QOLS'}   # Synthea's quality-of-life scores, not clinical events

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('--synthea-dir', required=True, help='Folder with patients.csv, conditions.csv, ...')
    parser.add_argument('--output-dir', required=True, help='MEDS root to create')
    parser.add_argument('--dataset-name', default=None, help='Name stored in metadata/dataset.json')
    parser.add_argument('--max-patients', type=int, default=None, help='First N patients of patients.csv')
    parser.add_argument('--keep-quality-scores', action='store_true',
                        help="Keep Synthea's QALY, DALY and QOLS rows, which are not clinical events")
    parser.add_argument('--subjects-per-shard', type=int, default=10_000)
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing output folder')
    args = parser.parse_args()
    
    adapter = SyntheaAdapter(args.synthea_dir)
    patients = adapter.load_patients(limit=args.max_patients)
    events = adapter.load_events(patient_ids=[p.patient_id for p in patients])
    if not args.keep_quality_scores:
        events = [e for e in events if e.code not in NOT_CLINICAL]
    write_meds(patients, events, args.output_dir, dataset_name=args.dataset_name or args.synthea_dir,
               subjects_per_shard=args.subjects_per_shard, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
