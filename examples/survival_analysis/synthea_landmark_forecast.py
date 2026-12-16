"""
Train the LSTM baseline on a forecasting question.

The question: an adult of 40 or older has no ischemic heart disease on record. Will a first diagnosis
follow within three years?

Ischemic heart disease means that the heart muscle gets too little blood, usually because the arteries
that supply it have narrowed. A heart attack is its best-known form, so a first heart attack counts as
the event as well.

How the question is put to the data:

1. It is asked on up to six dates, one year apart. The last one is three years before the data end, so
   that every answer is known.
2. On each date the model sees only what was recorded before it. Age and sex, which are known on the
   day, are added as a last visit.
3. Patients who already have the disease on that date, or who have died, are not asked.
4. Training, validation and test sets hold different patients. The same patient can be asked about on
   several dates, and those examples are nearly copies of each other.

The LSTM is scored next to two simpler models. The first knows only age and sex. The second is a
logistic regression that also sees which codes occur in the history, but not their order. An LSTM that
does not beat them has learned nothing from the sequence.

This is a survival question asked at a landmark with a single horizon: the chance that the event
happens within three years of the date the question is asked. `benchmark_survival.py` in this folder
asks the same kind of question of synthetic patients whose true risk is known, at several horizons and
with the models built for survival. This script asks it of Synthea records, which carry real dates.

With about 1,000 Synthea patients, the test set has only some 20 patients who develop the disease. The
printed 95% ranges show how much the scores could change with other test patients. They are wide, so use
the script to learn the workflow and more data to rank models.

The records can be read from Synthea's CSV files or from the same cohort converted to MEDS, the format
published EHR models read (`scripts/data/synthea_to_meds.py`). Both give the same questions.

Usage:
    python examples/survival_analysis/synthea_landmark_forecast.py --data-dir /path/to/synthea
    python examples/survival_analysis/synthea_landmark_forecast.py --data-dir /path/to/meds --data-format meds
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader

from ehrsequencing.data import (
    MEDSAdapter, PatientSequence, PatientSequenceBuilder, SyntheaAdapter, Visit, landmark_examples
)
from ehrsequencing.models import create_lstm_baseline
from ehrsequencing.training import Trainer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logging.getLogger('ehrsequencing.data.visit_grouper').setLevel(logging.WARNING)  # one line per patient
logger = logging.getLogger(__name__)

# SNOMED CT codes that count as the event
ISCHEMIC_HEART_DISEASE = {
    '414545008',  # ischemic heart disease
    '22298006',   # myocardial infarction (heart attack)
    '401303003',  # acute ST segment elevation myocardial infarction
    '401314000',  # acute non-ST segment elevation myocardial infarction
    '399211009',  # history of myocardial infarction
    '4557003',    # preinfarction syndrome (unstable angina)
}
# Yearly scores that the Synthea simulator writes next to the laboratory results. Not clinical codes.
NOT_CLINICAL = {'QALY', 'DALY', 'QOLS'}


def parse_args():
    parser = argparse.ArgumentParser(description='Forecast a first diagnosis of ischemic heart disease')
    parser.add_argument('--data-dir', required=True, help='Folder with the Synthea CSV files, or a MEDS root')
    parser.add_argument('--data-format', choices=['synthea', 'meds'], default='synthea',
                        help='synthea: CSV files; meds: a Synthea cohort converted by scripts/data/synthea_to_meds.py')
    parser.add_argument('--output-dir', default='output/synthea_landmark_forecast', help='Folder for the model and the scores')
    parser.add_argument('--max-patients', type=int, default=None, help='Use only the first N patients')
    parser.add_argument('--horizon-years', type=int, default=3, help='Length of the forecast window')
    parser.add_argument('--num-landmarks', type=int, default=6, help='Number of yearly dates to ask on')
    parser.add_argument('--min-age', type=int, default=40, help='Youngest age to ask about')
    parser.add_argument('--max-visits', type=int, default=50, help='Most recent visits the LSTM reads')
    parser.add_argument('--max-codes-per-visit', type=int, default=100)
    parser.add_argument('--model-size', default='small', choices=['small', 'medium', 'large'])
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-epochs', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--early-stopping-patience', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0, help='Seed for the split and the LSTM')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    return parser.parse_args()


def age_on(day: datetime, birth_date: datetime) -> float:
    return (day - birth_date).days / 365.25


def build_examples(args):
    """Load the records and turn them into questions. Returns the examples and the patients by id."""
    adapter = MEDSAdapter(args.data_dir) if args.data_format == 'meds' else SyntheaAdapter(args.data_dir)
    patients = {p.patient_id: p for p in adapter.load_patients(limit=args.max_patients)}
    events = [e for e in adapter.load_events(patient_ids=list(patients)) if e.code not in NOT_CLINICAL]
    
    data_end = max(e.timestamp for e in events)
    horizon_days = round(365.25 * args.horizon_years)
    last = pd.Timestamp(data_end).normalize() - pd.Timedelta(days=horizon_days)
    landmarks = [last - pd.DateOffset(years=k) for k in range(args.num_landmarks)]
    logger.info(f"Asking on {', '.join(str(t.date()) for t in sorted(landmarks))}")
    
    examples = []
    for ex in landmark_examples(events, ISCHEMIC_HEART_DISEASE, landmarks, horizon_days, data_end):
        patient = patients[ex.patient_id]
        died_before = patient.death_date is not None and patient.death_date < ex.landmark
        if died_before or age_on(ex.landmark, patient.birth_date) < args.min_age:
            continue
        examples.append(ex)
    return examples, patients


def split_by_patient(examples, seed):
    """60% of patients for training, 15% for validation, 25% for testing.
    
    Patients who develop the disease are dealt out separately, so every set gets its share of them.
    """
    label = {}
    for ex in examples:
        label[ex.patient_id] = max(ex.label, label.get(ex.patient_id, 0))
    
    rng, part_of = np.random.default_rng(seed), {}
    for value in (0, 1):
        ids = rng.permutation(sorted(p for p, y in label.items() if y == value))
        cuts = [round(0.60 * len(ids)), round(0.75 * len(ids))]
        for part, chunk in zip(('train', 'val', 'test'), np.split(ids, cuts)):
            part_of.update(dict.fromkeys(chunk, part))
    return {part: [ex for ex in examples if part_of[ex.patient_id] == part] for part in ('train', 'val', 'test')}


def question_visit(ex, patient) -> Visit:
    """Age (in bands of five years) and sex, as a visit on the day the question is asked."""
    band = int(age_on(ex.landmark, patient.birth_date) // 5 * 5)
    codes = [f'AGE_{band}', f'SEX_{patient.gender}']
    return Visit(visit_id=f'{ex.patient_id}_{ex.landmark.date()}', patient_id=ex.patient_id,
                 timestamp=ex.landmark, codes_by_type={'background': codes}, codes_flat=codes)


def encode(examples, patients, builder):
    """Examples as padded tensors, in the form the Trainer expects."""
    items = []
    for ex in examples:
        visits = ex.history + [question_visit(ex, patients[ex.patient_id])]
        encoded = builder.encode_sequence(PatientSequence(ex.patient_id, visits, len(visits)), return_tensors=True)
        items.append({
            'visit_codes': encoded['visit_codes'],
            'visit_mask': encoded['visit_mask'],
            'sequence_mask': encoded['sequence_mask'],
            'labels': torch.tensor([float(ex.label)]),
        })
    return items


def train_lstm(data, patients, args):
    """Train the LSTM, keep the epoch with the best validation loss, and return its test predictions."""
    torch.manual_seed(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    output_dir = Path(args.output_dir)
    
    builder = PatientSequenceBuilder(max_visits=args.max_visits, max_codes_per_visit=args.max_codes_per_visit)
    vocab = builder.build_vocabulary(  # from the training patients only
        [ex.history + [question_visit(ex, patients[ex.patient_id])] for ex in data['train']], min_frequency=20
    )
    loaders = {
        part: DataLoader(encode(examples, patients, builder), batch_size=args.batch_size, shuffle=part == 'train')
        for part, examples in data.items()
    }
    
    model = create_lstm_baseline(vocab_size=len(vocab), model_size=args.model_size)
    trainer = Trainer(
        model=model,
        optimizer=torch.optim.Adam(model.parameters(), lr=args.learning_rate),
        criterion=nn.BCEWithLogitsLoss(),
        device=device,
        early_stopping_patience=args.early_stopping_patience,
        checkpoint_dir=output_dir / 'checkpoints',
    )
    trainer.train(loaders['train'], loaders['val'], num_epochs=args.num_epochs)
    trainer.load_checkpoint('best_model.pt')
    
    torch.save(model.state_dict(), output_dir / 'final_model.pt')
    (output_dir / 'vocabulary.txt').write_text(''.join(f'{code}\t{i}\n' for code, i in vocab.items()))
    return np.concatenate([
        model.predict(*(batch[k].to(device) for k in ('visit_codes', 'visit_mask', 'sequence_mask'))).cpu().numpy()
        for batch in loaders['test']
    ]).ravel()


def logistic_regression(data, patients, use_codes):
    """Test predictions from age and sex, with or without the set of codes seen in the history."""
    def features(ex):
        patient = patients[ex.patient_id]
        x = {'age': (age_on(ex.landmark, patient.birth_date) - 60) / 10, f'sex_{patient.gender}': 1}
        if use_codes:
            x.update({f'code_{c}': 1 for visit in ex.history for c in visit.get_all_codes()})
        return x
    
    def labels(part):
        return [ex.label for ex in data[part]]
    
    best = None
    for strength in (0.001, 0.01, 0.1, 1.0):  # regularization, chosen on the validation patients
        model = make_pipeline(DictVectorizer(), LogisticRegression(C=strength, max_iter=5000))
        model.fit([features(ex) for ex in data['train']], labels('train'))
        p = model.predict_proba([features(ex) for ex in data['val']])[:, 1]
        loss = -np.mean(np.log(np.where(labels('val'), p, 1 - p)))
        if best is None or loss < best[0]:
            best = (loss, model)
    return best[1].predict_proba([features(ex) for ex in data['test']])[:, 1]


def score(examples, predictions, repeats=1000, seed=0):
    """AUC with a 95% range over resampled test patients, average precision, and mean forecast."""
    y = np.array([ex.label for ex in examples])
    rows = {}
    for i, ex in enumerate(examples):
        rows.setdefault(ex.patient_id, []).append(i)
    rows, rng, aucs = list(rows.values()), np.random.default_rng(seed), []
    for _ in range(repeats):
        pick = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        if 0 < y[pick].sum() < len(pick):
            aucs.append(roc_auc_score(y[pick], predictions[pick]))
    low, high = np.percentile(aucs, [2.5, 97.5])
    return {'auc': roc_auc_score(y, predictions), 'auc_low': low, 'auc_high': high,
            'average_precision': average_precision_score(y, predictions), 'mean_forecast': predictions.mean()}


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    examples, patients = build_examples(args)
    data = split_by_patient(examples, args.seed)
    for part, part_examples in data.items():
        cases = {ex.patient_id for ex in part_examples if ex.label}
        logger.info(f"{part}: {len({ex.patient_id for ex in part_examples})} patients, "
                    f"{len(part_examples)} examples, {sum(ex.label for ex in part_examples)} positive "
                    f"from {len(cases)} patients")
        if not cases:
            raise SystemExit(f"No patient in the {part} set develops the disease. Use more patients.")
    
    results = pd.DataFrame({
        'Age and sex': score(data['test'], logistic_regression(data, patients, use_codes=False)),
        'Age, sex and codes, no order': score(data['test'], logistic_regression(data, patients, use_codes=True)),
        'LSTM': score(data['test'], train_lstm(data, patients, args)),
    }).T
    results.to_csv(Path(args.output_dir) / 'test_scores.csv', index_label='model')
    
    observed = np.mean([ex.label for ex in data['test']])
    print(f"\nFirst diagnosis of ischemic heart disease within {args.horizon_years} years, test patients")
    print(results.round(3).to_string())
    print(f"\nObserved share of positive examples: {observed:.3f}. A useless model has an AUC of 0.5 "
          f"and an average precision of {observed:.3f}.")


if __name__ == '__main__':
    main()
