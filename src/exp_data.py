"""
Dataset + transforms for the structured experiments (train_exp.py / evaluate.py).

Kept separate from src/dataset.py so the deployed code path is untouched.
Differences from src/dataset.py:
  * works from patient-level split dataframes (src/splits.py)
  * CLAHE can be applied identically in train and eval (--clahe fixed)
  * demographics mode: full | none | dropout (train) | missing (eval robustness)
  * label policy: ones_zeros (original) | smooth (uncertain -> random soft label)
  * label set: 5 classes (original) or all 14 CheXpert observations
Evaluation ALWAYS uses hard U-Ones/U-Zeros labels so runs stay comparable.
"""
import os

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.dataset import DISEASE_COLS, encode_demographics

CHEXPERT_14 = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity',
    'Lung Lesion', 'Edema', 'Consolidation', 'Pneumonia', 'Atelectasis',
    'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture', 'Support Devices',
]
LABEL_SETS = {'five': DISEASE_COLS, 'chexpert14': CHEXPERT_14}

# Same convention as the original pipeline: uncertain -> 1 for these, -> 0 for the rest.
U_ONES = {'Atelectasis', 'Edema'}
DEFAULT_AGE = 60.0  # matches the inference-time default when age is missing


def hard_labels(df, cols):
    arr = np.nan_to_num(df[cols].to_numpy(dtype=np.float32), nan=0.0)
    for j, c in enumerate(cols):
        unc = arr[:, j] == -1
        arr[unc, j] = 1.0 if c in U_ONES else 0.0
    return arr


def uncertain_mask(df, cols):
    return df[cols].to_numpy(dtype=np.float32) == -1


def build_transform(train, img_size=224, clahe='fixed'):
    norm = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if not train:
        return A.Compose([
            A.Resize(img_size, img_size),
            A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=1.0),
            norm, ToTensorV2(),
        ])
    clahe_p = 1.0 if clahe == 'fixed' else 0.5   # 'orig' = the original (mismatched) setting
    return A.Compose([
        A.Resize(img_size, img_size),
        A.GaussianBlur(blur_limit=(3, 3), p=0.3),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=clahe_p),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.Sharpen(alpha=(0.2, 0.4), lightness=(0.8, 1.2), p=0.3),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
        A.Affine(translate_percent=0.03, scale=(0.97, 1.03), rotate=(-5, 5), p=0.3),
        norm, ToTensorV2(),
    ])


class ExpDataset(Dataset):
    def __init__(self, df, cols, dataset_root, img_size=224, train=False,
                 label_policy='ones_zeros', demo_mode='full', demo_dropout=0.25,
                 clahe='fixed'):
        self.df = df.reset_index(drop=True)
        self.cols = list(cols)
        self.train = train
        self.label_policy = label_policy
        self.demo_mode = demo_mode
        self.demo_dropout = demo_dropout
        self.paths = [os.path.join(dataset_root, p.replace('CheXpert-v1.0-small/', ''))
                      for p in self.df['Path']]
        self.hard = hard_labels(self.df, self.cols)
        self.unc = uncertain_mask(self.df, self.cols)
        self.ages = self.df['Age'].fillna(DEFAULT_AGE).to_numpy(dtype=float)
        self.sexes = self.df['Sex'].fillna('Unknown').to_numpy()
        self.transform = build_transform(train, img_size, clahe)

    def __len__(self):
        return len(self.df)

    def _demographics(self, i):
        missing = encode_demographics(age=DEFAULT_AGE, sex='Unknown')
        if self.demo_mode == 'none':
            return torch.zeros(2, dtype=torch.float32)
        if self.demo_mode == 'missing':
            return missing
        if self.demo_mode == 'dropout' and self.train and torch.rand(1).item() < self.demo_dropout:
            return missing
        return encode_demographics(age=float(self.ages[i]), sex=str(self.sexes[i]))

    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert('RGB'))
        img = self.transform(image=img)['image']

        y = self.hard[i].copy()
        if self.train and self.label_policy == 'smooth':
            for j in np.where(self.unc[i])[0]:
                r = torch.rand(1).item()
                # uncertain -> soft label (U-Ones classes: 0.55-0.85, others: 0.0-0.30)
                y[j] = 0.55 + 0.30 * r if self.cols[j] in U_ONES else 0.30 * r
        return img, torch.from_numpy(y), self._demographics(i)


def make_loader(df, cols, dataset_root, batch_size, shuffle, num_workers, **kw):
    ds = ExpDataset(df, cols, dataset_root, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0), ds
