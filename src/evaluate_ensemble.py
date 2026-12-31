"""
Ensemble of the two final models: choose its weight on validation, then
evaluate it ONCE on the held-out patient-level test split.

No inference is run here. Both steps read the logits that src/calibrate.py
saved for each run (val_logits.npz, test_logits.npz) and the per-class Platt
calibration in calibration.json, so the ensemble score is exactly what the
backend serves: a weighted average of the two models' calibrated scores.

Step 1, validation only (never opens test_logits.npz):

  python -m src.evaluate_ensemble fit

  Grid-searches the weight of EfficientNet-B0 (MobileNetV2 gets the rest) on
  validation mean AUC. The project rule for adopting any change applies: a
  non-equal weight is adopted only if it beats equal weights by more than
  0.005 mean AUC. Writes runs/eval/<name>/weights.json.

Step 2, once, after the weight and thresholds are frozen:

  python -m src.evaluate_ensemble test

  Reads the frozen weight from weights.json and the review thresholds from
  src/models/serving_thresholds.json (refusing to run if they disagree) and
  writes metrics.json, report.md and preds.csv to runs/eval/<name>_test/.

TorchXRayVision is not part of this ensemble; see src/models/serving.py.
"""
import argparse
import json
import os

import numpy as np

from src.models import serving

EFF, MOB = 'efficientnet_b0', 'mobilenet_v2'
DEFAULT_RUNS = {EFF: os.path.join('runs', 'final_effnet_v1'), MOB: os.path.join('runs', 'final_mobilenet_v1')}
MIN_GAIN = 0.005   # project rule: a change counts only if it beats the baseline by more than this


# ── Pure helpers (unit-tested) ────────────────────────────────────

def blend(p_eff, p_mob, w_eff: float):
    """Weighted average of two models' calibrated scores."""
    return w_eff * np.asarray(p_eff) + (1.0 - w_eff) * np.asarray(p_mob)


def mean_auc(y, p) -> float:
    from sklearn.metrics import roc_auc_score
    return float(np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(y.shape[1])]))


def fit_weight(p_eff, p_mob, y, min_gain: float = MIN_GAIN, step: float = 0.05) -> dict:
    """
    Grid search of EfficientNet's weight on mean AUC. Returns the whole grid,
    the best weight, and the weight actually adopted under the min_gain rule.
    """
    weights = np.round(np.arange(0.0, 1.0 + step / 2, step), 4)
    grid = [{'weight': float(w), 'mean_auc': mean_auc(y, blend(p_eff, p_mob, w))} for w in weights]
    equal = next(r['mean_auc'] for r in grid if abs(r['weight'] - 0.5) < 1e-9)
    best = max(grid, key=lambda r: r['mean_auc'])
    gain = best['mean_auc'] - equal
    adopted = bool(gain > min_gain)
    return {
        'grid': grid,
        'equal_mean_auc': equal,
        'best_weight': best['weight'],
        'best_mean_auc': best['mean_auc'],
        'gain_over_equal': gain,
        'min_gain': min_gain,
        'adopted': adopted,
        'adopted_weight': best['weight'] if adopted else 0.5,
    }


def operating_points(y, p, cols, thresholds: dict) -> dict:
    """Sensitivity, specificity, flag rate and PPV per class at the given thresholds."""
    out = {}
    for j, c in enumerate(cols):
        pos = y[:, j] > 0.5
        flag = p[:, j] >= thresholds[c]
        tp, fp = int((flag & pos).sum()), int((flag & ~pos).sum())
        out[c] = {
            'threshold':   float(thresholds[c]),
            'sensitivity': tp / int(pos.sum()) if pos.any() else None,
            'specificity': int((~flag & ~pos).sum()) / int((~pos).sum()) if (~pos).any() else None,
            'flag_rate':   float(flag.mean()),
            'ppv':         tp / (tp + fp) if (tp + fp) else None,
        }
    return out


def check_aligned(ids_a, y_a, ids_b, y_b) -> None:
    if not (np.array_equal(ids_a, ids_b) and np.array_equal(y_a, y_b)):
        raise ValueError('the two runs were not scored on the same rows in the same order')


# ── Loading ───────────────────────────────────────────────────────

def _calibrated(run_dir, split):
    with open(os.path.join(run_dir, 'calibration.json'), encoding='utf-8') as f:
        cal = json.load(f)
    z = np.load(os.path.join(run_dir, f'{split}_logits.npz'), allow_pickle=True)
    return serving.apply_platt(z['logits'], cal['a'], cal['b']), z['labels'], z['patient_id'], list(cal['classes'])


def _load_split(runs, split):
    p_eff, y, ids, cols = _calibrated(runs[EFF], split)
    p_mob, y2, ids2, cols2 = _calibrated(runs[MOB], split)
    if cols != cols2:
        raise ValueError('the two runs have different classes')
    check_aligned(ids, y, ids2, y2)
    return p_eff, p_mob, y, ids, cols


# ── Commands ──────────────────────────────────────────────────────

def cmd_fit(a):
    from src.eval_metrics import ece_binary
    runs = {EFF: a.efficientnet_run, MOB: a.mobilenet_run}
    p_eff, p_mob, y, ids, cols = _load_split(runs, 'val')
    fit = fit_weight(p_eff, p_mob, y, min_gain=a.min_gain)

    print(f'validation: {len(y)} images, {len(set(ids.tolist()))} patients')
    print('| EfficientNet weight | Val mean AUC |\n|---|---|')
    for r in fit['grid']:
        mark = '  <- equal' if abs(r['weight'] - 0.5) < 1e-9 else ('  <- best' if r['weight'] == fit['best_weight'] else '')
        print(f"| {r['weight']:.2f} | {r['mean_auc']:.4f} |{mark}")
    print(f"\nbest weight {fit['best_weight']:.2f}: {fit['best_mean_auc']:.4f}, equal weights: {fit['equal_mean_auc']:.4f}, "
          f"gain {fit['gain_over_equal']:+.4f} (rule: adopt only if > {fit['min_gain']})")
    print(f"ADOPTED weight for EfficientNet-B0: {fit['adopted_weight']:.2f}")

    p = blend(p_eff, p_mob, fit['adopted_weight'])
    fit['val_ece_per_class'] = {c: ece_binary(y[:, j], p[:, j]) for j, c in enumerate(cols)}
    fit['val_ece_mean'] = float(np.mean(list(fit['val_ece_per_class'].values())))
    fit['val_single_model_mean_auc'] = {EFF: mean_auc(y, p_eff), MOB: mean_auc(y, p_mob)}
    fit['weights'] = {EFF: fit['adopted_weight'], MOB: round(1.0 - fit['adopted_weight'], 4)}
    fit['split'] = 'val'
    print(f"validation ECE of the adopted ensemble (no further calibration): mean {fit['val_ece_mean']:.4f}")

    out = os.path.join(a.out_dir, a.name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'weights.json'), 'w', encoding='utf-8') as f:
        json.dump(fit, f, indent=2)
    print(f"saved {os.path.join(out, 'weights.json')}")


def cmd_test(a):
    import pandas as pd
    from src.eval_metrics import cluster_bootstrap_ci, markdown_table, per_class_metrics, subgroup_auc
    from src.exp_data import DEFAULT_AGE, uncertain_mask
    from src.splits import load_split_df

    with open(os.path.join(a.out_dir, a.name, 'weights.json'), encoding='utf-8') as f:
        frozen = json.load(f)['weights']
    thr_doc = serving.load_thresholds()
    served = {m: float(w) for m, w in thr_doc['weights'].items()}
    if any(abs(served[m] - frozen[m]) > 1e-9 for m in frozen):
        raise SystemExit(f'weights in serving_thresholds.json {served} differ from the frozen validation choice '
                         f'{frozen}; re-run src.export_serving first')
    thresholds = {c: v['threshold'] for c, v in thr_doc['classes'].items()}

    runs = {EFF: a.efficientnet_run, MOB: a.mobilenet_run}
    p_eff, p_mob, Y, ids, cols = _load_split(runs, 'test')
    P = blend(p_eff, p_mob, frozen[EFF])

    df = load_split_df(a.dataset_root, 'test', a.splits_dir)
    if list(df['patient_id'].astype(str)) != list(ids):
        raise SystemExit('test split rows do not match the saved logits')
    U = uncertain_mask(df, cols)
    ages = df['Age'].fillna(DEFAULT_AGE).to_numpy(dtype=float)
    sexes = df['Sex'].fillna('Unknown').to_numpy()

    metrics = per_class_metrics(Y, P, U, cols)
    ci = cluster_bootstrap_ci(Y, P, ids, cols, n_boot=a.bootstrap)
    sub = subgroup_auc(Y, P, ages, sexes, cols)
    ops = operating_points(Y, P, cols, thresholds)
    singles = {}
    for key, p in ((EFF, p_eff), (MOB, p_mob)):
        m = per_class_metrics(Y, p, U, cols)['_mean']
        singles[key] = {'auc': m['auc'], 'auprc': m['auprc'], 'ece': m['ece']}

    name = f'{a.name}_test'
    out = os.path.join(a.out_dir, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump({'split': 'test', 'images': int(len(Y)), 'patients': int(len(set(ids.tolist()))),
                   'serving_version': thr_doc['serving_version'], 'weights': frozen,
                   'calibration': 'per-class Platt per model, no further calibration of the average',
                   'metrics': metrics, 'ci95_auc': ci, 'subgroups': sub,
                   'operating_points': ops, 'single_models_calibrated': singles}, f, indent=2)
    pred = pd.DataFrame({'Path': df['Path'], 'patient_id': df['patient_id']})
    for j, c in enumerate(cols):
        pred[f'y_{c}'] = Y[:, j]
        pred[f'p_{c}'] = P[:, j]
    pred.to_csv(os.path.join(out, 'preds.csv'), index=False)

    lines = [f'# {name}', '',
             f"split=test, images={len(Y)}, weights={frozen}, version={thr_doc['serving_version']}", '',
             'Ensemble = weighted average of the two models\' per-class calibrated scores (TorchXRayVision not included).',
             '', markdown_table(metrics, ci, cols), '',
             '| Class | Threshold | Sensitivity | Specificity | Flag rate | PPV |', '|---|---|---|---|---|---|']
    lines += [f"| {c} | {o['threshold']:.4f} | {o['sensitivity']:.3f} | {o['specificity']:.3f} | "
              f"{o['flag_rate']:.3f} | {o['ppv']:.3f} |" for c, o in ops.items()]
    lines += ['', '| Model (calibrated) | Mean AUC | Mean AUPRC | Mean ECE |', '|---|---|---|---|']
    lines += [f"| {k} | {v['auc']:.4f} | {v['auprc']:.4f} | {v['ece']:.4f} |" for k, v in singles.items()]
    m = metrics['_mean']
    lines += [f"| ensemble | {m['auc']:.4f} | {m['auprc']:.4f} | {m['ece']:.4f} |",
              '', '| Subgroup | n | Mean AUC |', '|---|---|---|']
    lines += [f"| {g} | {v['_n']} | {v['_mean']:.3f} |" for g, v in sub.items()]
    report = '\n'.join(lines) + '\n'
    with open(os.path.join(out, 'report.md'), 'w', encoding='utf-8') as f:
        f.write(report)
    print('\n' + report)
    print(f'saved to {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['fit', 'test'])
    ap.add_argument('--efficientnet-run', default=DEFAULT_RUNS[EFF])
    ap.add_argument('--mobilenet-run', default=DEFAULT_RUNS[MOB])
    ap.add_argument('--name', default='final_ensemble_v1')
    ap.add_argument('--out-dir', default=os.path.join('runs', 'eval'))
    ap.add_argument('--min-gain', type=float, default=MIN_GAIN)
    ap.add_argument('--bootstrap', type=int, default=200)
    ap.add_argument('--dataset-root', default=r'D:\Datasets\CheXpert-v1.0-small')
    ap.add_argument('--splits-dir', default='splits')
    a = ap.parse_args()
    (cmd_fit if a.command == 'fit' else cmd_test)(a)


if __name__ == '__main__':
    main()
