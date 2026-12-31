"""
Post-hoc probability calibration, fitted on the VALIDATION split only.

Why: Step 0 showed the legacy models are badly calibrated (mean ECE 0.17), and one global
temperature barely helps. Monotone calibration does not change AUC/AUPRC, only the
probabilities the app shows as "confidence".

Methods compared (chosen by 2-fold cross-fitting on val, split by PATIENT):
  none  - raw sigmoid(logit)
  temp  - one global temperature
  platt - per-class  sigmoid(a * logit + b)
The simplest method within 0.002 mean ECE of the best is chosen. Test is read only to REPORT the
result; it never influences the choice.

  python -m src.calibrate --checkpoint runs\\<run>\\best.pth

Writes next to the checkpoint: calibration.json, val_logits.npz, test_logits.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval_metrics import ece_binary  # noqa: E402

METHODS = ['none', 'temp', 'platt']


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def fit_temperature(z, y):
    z, y = z.astype(np.float64), y.astype(np.float64)

    def bce(T):
        s = z / T
        return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))

    grid = np.linspace(0.5, 4.0, 351)
    return float(grid[int(np.argmin([bce(T) for T in grid]))])


def fit_platt(z, y):
    from sklearn.linear_model import LogisticRegression
    if y.min() == y.max():
        return 1.0, 0.0
    m = LogisticRegression(C=1e6, max_iter=2000).fit(z.reshape(-1, 1), y)
    a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    return (a, b) if a > 0 else (1.0, 0.0)      # never let calibration flip the ranking


def fit_method(method, z, y):
    if method == 'none':
        return {'method': 'none'}
    if method == 'temp':
        return {'method': 'temp', 'T': fit_temperature(z, y)}
    if method == 'platt':
        ab = [fit_platt(z[:, j], y[:, j]) for j in range(z.shape[1])]
        return {'method': 'platt', 'a': [p[0] for p in ab], 'b': [p[1] for p in ab]}
    raise ValueError(method)


def apply_calibration(cal, logits):
    m = cal['method']
    if m == 'none':
        return _sig(logits)
    if m == 'temp':
        return _sig(logits / cal['T'])
    return _sig(logits * np.array(cal['a']) + np.array(cal['b']))


def per_class_ece(cal, z, y):
    p = apply_calibration(cal, z)
    return [ece_binary(y[:, j], p[:, j]) for j in range(y.shape[1])]


def select_calibration(logits, labels, groups, seed=0, tol=0.002):
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    half = np.isin(groups, uniq[:len(uniq) // 2])
    folds = [(half, ~half), (~half, half)]
    cv = {}
    for m in METHODS:
        s = []
        for fit_idx, ev_idx in folds:
            cal = fit_method(m, logits[fit_idx], labels[fit_idx])
            s.append(float(np.mean(per_class_ece(cal, logits[ev_idx], labels[ev_idx]))))
        cv[m] = float(np.mean(s))
    best = min(cv.values())
    chosen = next(m for m in METHODS if cv[m] <= best + tol)    # simplest within tol of the best
    cal = fit_method(chosen, logits, labels)
    cal['cv_ece'] = cv
    return cal


def _logits_for_split(model, cols, cfg, split, a, device):
    import torch
    from src.exp_data import make_loader
    from src.splits import load_split_df
    from src.train_exp import collect_logits
    df = load_split_df(a.dataset_root, split, a.splits_dir)
    demo = 'none' if cfg.get('demo') == 'none' else 'full'
    loader, ds = make_loader(df, cols, a.dataset_root, a.batch_size, False, a.num_workers,
                             img_size=cfg.get('img_size', 224), train=False,
                             label_policy='ones_zeros', demo_mode=demo, clahe='fixed')
    logits, labels = collect_logits(model, loader, device, device.type == 'cuda')
    return logits, labels, ds.df['patient_id'].astype(str).values


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', required=True, help='best.pth (uncalibrated) from a training run')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--dataset-root', default=r'D:\Datasets\CheXpert-v1.0-small')
    ap.add_argument('--splits-dir', default='splits')
    a = ap.parse_args()

    import torch
    from src.train_exp import build_model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    cols, cfg = ckpt['disease_cols'], ckpt.get('config', {})
    model = build_model(ckpt['model_type'], len(cols)).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    out = os.path.dirname(os.path.abspath(a.checkpoint))

    zv, yv, gv = _logits_for_split(model, cols, cfg, 'val', a, device)
    np.savez(os.path.join(out, 'val_logits.npz'), logits=zv, labels=yv, patient_id=gv)
    cal = select_calibration(zv, yv, gv)
    cal['classes'] = cols
    print(f"validation cross-fit ECE by method: {cal['cv_ece']}")
    print(f"chosen on validation: {cal['method']}")

    zt, yt, gt = _logits_for_split(model, cols, cfg, 'test', a, device)
    np.savez(os.path.join(out, 'test_logits.npz'), logits=zt, labels=yt, patient_id=gt)
    raw = per_class_ece({'method': 'none'}, zt, yt)
    new = per_class_ece(cal, zt, yt)
    rows = ['| Class | ECE raw | ECE calibrated |', '|---|---|---|']
    rows += [f'| {c} | {r:.3f} | {n:.3f} |' for c, r, n in zip(cols, raw, new)]
    rows.append(f'| MEAN | {np.mean(raw):.3f} | {np.mean(new):.3f} |')
    cal['test_ece_raw_mean'], cal['test_ece_calibrated_mean'] = float(np.mean(raw)), float(np.mean(new))
    with open(os.path.join(out, 'calibration.json'), 'w') as f:
        json.dump(cal, f, indent=2)
    print('\nTEST ECE (reported only; not used for the choice)\n' + '\n'.join(rows))
    print(f'\nsaved {os.path.join(out, "calibration.json")}')


if __name__ == '__main__':
    main()
