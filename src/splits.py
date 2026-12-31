"""
Patient-level train / val / test splits for CheXpert (frontal views only).

WHY: the original pipeline split by IMAGE, so the same patient could appear in
both train and val (CheXpert has several studies per patient). That inflates
validation AUC. Here whole patients are assigned to exactly one split.

Outputs (small, deterministic, meant to be committed):
    splits/patients_train.txt, patients_val.txt, patients_test.txt
    splits/split_info.json   (counts, label prevalence, leakage of the old split)

The official CheXpert valid.csv (radiologist-consensus labels, different
patients) is exposed as split 'official_valid' and is never used for training
or model selection.

Usage (from the repo root):
    python -m src.splits --dataset-root "D:\\Datasets\\CheXpert-v1.0-small"
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FIVE = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']
STRATA_COLS = ['Pleural Effusion', 'Edema']
SPLIT_NAMES = ('train', 'val', 'test')


def _read_frontal(csv_path):
    df = pd.read_csv(csv_path)
    df = df[df['Frontal/Lateral'] == 'Frontal'].reset_index(drop=True)
    df['patient_id'] = df['Path'].str.extract(r'(patient\d+)', expand=False)
    return df


def make_splits(dataset_root, out_dir='splits', val_frac=0.10, test_frac=0.10, seed=42):
    df = _read_frontal(os.path.join(dataset_root, 'train.csv'))

    # Patient-level strata: does the patient have any positive effusion / edema?
    pos = pd.DataFrame({c: (df[c] == 1) for c in STRATA_COLS})
    pos['patient_id'] = df['patient_id']
    per_patient = pos.groupby('patient_id').any()
    strata = per_patient['Pleural Effusion'].astype(int) * 2 + per_patient['Edema'].astype(int)
    patients = per_patient.index.to_numpy()

    rest, test = train_test_split(
        patients, test_size=test_frac, random_state=seed,
        stratify=strata.loc[patients].values)
    train, val = train_test_split(
        rest, test_size=val_frac / (1.0 - test_frac), random_state=seed,
        stratify=strata.loc[rest].values)

    sets = {'train': set(train), 'val': set(val), 'test': set(test)}
    assert not (sets['train'] & sets['val']), 'train/val patient overlap'
    assert not (sets['train'] & sets['test']), 'train/test patient overlap'
    assert not (sets['val'] & sets['test']), 'val/test patient overlap'

    os.makedirs(out_dir, exist_ok=True)
    for name, ids in sets.items():
        with open(os.path.join(out_dir, f'patients_{name}.txt'), 'w') as f:
            f.write('\n'.join(sorted(ids)) + '\n')

    info = {
        'seed': seed, 'val_frac': val_frac, 'test_frac': test_frac,
        'frontal_images_total': int(len(df)),
        'patients_total': int(len(patients)),
        'splits': {},
    }
    for name, ids in sets.items():
        sub = df[df['patient_id'].isin(ids)]
        info['splits'][name] = {
            'patients': len(ids),
            'images': int(len(sub)),
            'positive_share': {c: round(float((sub[c] == 1).mean()), 4) for c in FIVE},
            'uncertain_share': {c: round(float((sub[c] == -1).mean()), 4) for c in FIVE},
        }

    # Official validation set must not share patients with train.csv
    valid_path = os.path.join(dataset_root, 'valid.csv')
    if os.path.exists(valid_path):
        v = _read_frontal(valid_path)
        overlap = set(v['patient_id']) & set(patients)
        info['official_valid'] = {'images': int(len(v)), 'patients': int(v['patient_id'].nunique()),
                                  'patient_overlap_with_train_csv': len(overlap)}

    info['legacy_split_leakage'] = legacy_split_leakage(df)
    with open(os.path.join(out_dir, 'split_info.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info


def legacy_split_leakage(df):
    """Re-create the ORIGINAL image-level split and measure patient overlap."""
    eff = df['Pleural Effusion'].fillna(0).replace(-1, 0).astype(int)
    tr_idx, va_idx = train_test_split(
        np.arange(len(df)), test_size=0.15, random_state=42, stratify=eff)
    tr_p = set(df['patient_id'].iloc[tr_idx])
    va_p = df['patient_id'].iloc[va_idx]
    shared = set(va_p) & tr_p
    return {
        'val_images': int(len(va_idx)),
        'val_patients': int(va_p.nunique()),
        'val_patients_also_in_train': len(shared),
        'share_of_val_patients_leaked': round(len(shared) / max(1, va_p.nunique()), 4),
        'share_of_val_images_from_leaked_patients': round(float(va_p.isin(shared).mean()), 4),
    }


def load_split_df(dataset_root, split, splits_dir='splits'):
    """Return the dataframe (frontal rows) for 'train' | 'val' | 'test' | 'official_valid'."""
    if split == 'official_valid':
        return _read_frontal(os.path.join(dataset_root, 'valid.csv'))
    if split not in SPLIT_NAMES:
        raise ValueError(f'unknown split {split!r}')
    with open(os.path.join(splits_dir, f'patients_{split}.txt')) as f:
        ids = set(line.strip() for line in f if line.strip())
    df = _read_frontal(os.path.join(dataset_root, 'train.csv'))
    return df[df['patient_id'].isin(ids)].reset_index(drop=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset-root', default=r'D:\Datasets\CheXpert-v1.0-small')
    ap.add_argument('--out', default='splits')
    ap.add_argument('--val-frac', type=float, default=0.10)
    ap.add_argument('--test-frac', type=float, default=0.10)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    info = make_splits(a.dataset_root, a.out, a.val_frac, a.test_frac, a.seed)
    print(json.dumps(info, indent=2))
    leak = info['legacy_split_leakage']
    print(f"\nOLD image-level split: {leak['share_of_val_patients_leaked']:.1%} of validation patients "
          f"also appeared in training.")
