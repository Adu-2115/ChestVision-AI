"""
Evaluate a checkpoint on a held-out split and write a full report.

  python -m src.evaluate --checkpoint checkpoints_efficientnet\\efficientnet_best_model_calibrated.pth --model efficientnet --split test

Splits: val | test | official_valid   (official_valid = radiologist-consensus labels)
--demo-mode: full (real age/sex) | none (zeros) | missing (age 60 / sex Unknown, the inference default)
  Running an existing model with 'full' vs 'missing' shows how much it leans on demographics.

Outputs to runs/eval/<name>/ : metrics.json, report.md, preds.csv
Logits are divided by the checkpoint's stored temperature (identity for uncalibrated checkpoints).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval_metrics import (cluster_bootstrap_ci, markdown_table, per_class_metrics,   # noqa: E402
                              subgroup_auc)
from src.exp_data import LABEL_SETS, make_loader                                         # noqa: E402
from src.splits import load_split_df                                                     # noqa: E402


def build_model(name, num_classes):
    if name == 'efficientnet':
        from src.models.densenet import get_model
    elif name == 'mobilenet':
        from src.models.mobilenet import get_model
    else:
        raise ValueError(name)
    return get_model(num_classes=num_classes)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model', choices=['efficientnet', 'mobilenet'], required=True)
    ap.add_argument('--split', choices=['val', 'test', 'official_valid'], default='test')
    ap.add_argument('--labels', choices=list(LABEL_SETS), default='five')
    ap.add_argument('--img-size', type=int, default=224)
    ap.add_argument('--demo-mode', choices=['full', 'none', 'missing'], default='full')
    ap.add_argument('--name', default='')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--bootstrap', type=int, default=200)
    ap.add_argument('--dataset-root', default=r'D:\Datasets\CheXpert-v1.0-small')
    ap.add_argument('--splits-dir', default='splits')
    ap.add_argument('--out-dir', default=os.path.join('runs', 'eval'))
    ap.add_argument('--limit', type=int, default=0, help='debug: first N images only')
    return ap.parse_args()


def main():
    a = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    cols = ckpt.get('disease_cols') or LABEL_SETS[a.labels]
    model = build_model(a.model, len(cols)).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    T = float(model.temperature.item())

    df = load_split_df(a.dataset_root, a.split, a.splits_dir)
    if a.limit:
        df = df.iloc[:a.limit]
    loader, ds = make_loader(df, cols, a.dataset_root, a.batch_size, False, a.num_workers,
                             img_size=a.img_size, train=False, label_policy='ones_zeros',
                             demo_mode=a.demo_mode, clahe='fixed')
    print(f'split={a.split} images={len(ds)} patients={df["patient_id"].nunique()} '
          f'demo_mode={a.demo_mode} temperature={T:.4f}')

    probs = []
    with torch.no_grad():
        for images, _, demo in loader:
            with torch.autocast(device_type='cuda', enabled=use_amp):
                logits = model(images.to(device), demo.to(device))
            probs.append(torch.sigmoid(logits.float() / T).cpu().numpy())
    P = np.concatenate(probs)
    Y, U = ds.hard, ds.unc

    metrics = per_class_metrics(Y, P, U, cols)
    ci = cluster_bootstrap_ci(Y, P, ds.df['patient_id'].to_numpy(), cols, n_boot=a.bootstrap)
    sub = subgroup_auc(Y, P, ds.ages, ds.sexes, cols)

    name = a.name or f"{os.path.splitext(os.path.basename(a.checkpoint))[0]}_{a.split}_{a.demo_mode}"
    out = os.path.join(a.out_dir, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump({'checkpoint': a.checkpoint, 'split': a.split, 'demo_mode': a.demo_mode,
                   'temperature': T, 'images': len(ds), 'metrics': metrics, 'ci95_auc': ci,
                   'subgroups': sub}, f, indent=2)
    pred = pd.DataFrame({'Path': ds.df['Path'], 'patient_id': ds.df['patient_id']})
    for j, c in enumerate(cols):
        pred[f'y_{c}'] = Y[:, j]
        pred[f'p_{c}'] = P[:, j]
    pred.to_csv(os.path.join(out, 'preds.csv'), index=False)

    table = markdown_table(metrics, ci, cols)
    sub_lines = ['', '| Subgroup | n | Mean AUC |', '|---|---|---|']
    sub_lines += [f"| {g} | {v['_n']} | {v['_mean']:.3f} |" for g, v in sub.items()]
    report = (f"# {name}\n\nsplit={a.split}, images={len(ds)}, demo_mode={a.demo_mode}, T={T:.4f}\n\n"
              f"{table}\n" + "\n".join(sub_lines) + "\n")
    with open(os.path.join(out, 'report.md'), 'w') as f:
        f.write(report)
    print('\n' + report)
    print(f'saved to {out}')


if __name__ == '__main__':
    main()
