"""
Metrics for multi-label chest X-ray evaluation. numpy/sklearn only (no torch),
so it can be unit-tested anywhere.

Per class: AUC, AUC excluding uncertain labels, AUPRC, Brier, ECE, prevalence.
Uncertainty: patient-level (cluster) bootstrap, because several images belong
to one patient and are not independent.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def safe_auc(y, p):
    y = np.asarray(y)
    if y.size == 0 or y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, p))


def ece_binary(y, p, n_bins=10):
    """Expected calibration error for one binary task (equal-width bins)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    idx = np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def per_class_metrics(Y, P, U, cols):
    """Y hard labels (N,C), P probabilities (N,C), U uncertain mask (N,C)."""
    out = {}
    for j, c in enumerate(cols):
        y, p, u = Y[:, j], P[:, j], U[:, j]
        keep = ~u
        out[c] = {
            'n': int(len(y)),
            'prevalence': float(y.mean()),
            'auc': safe_auc(y, p),
            'auc_certain_only': safe_auc(y[keep], p[keep]),
            'auprc': float(average_precision_score(y, p)) if y.max() > 0 else float('nan'),
            'brier': float(np.mean((p - y) ** 2)),
            'ece': ece_binary(y, p),
        }
    out['_mean'] = {
        k: float(np.nanmean([out[c][k] for c in cols]))
        for k in ('auc', 'auc_certain_only', 'auprc', 'brier', 'ece')
    }
    return out


def cluster_bootstrap_ci(Y, P, patient_ids, cols, n_boot=200, seed=0, alpha=0.05):
    """95% CI for per-class and mean AUC via patient-level bootstrap."""
    codes, uniques = pd.factorize(np.asarray(patient_ids))
    order = np.argsort(codes, kind='stable')
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        sel = rng.integers(0, len(uniques), len(uniques))
        idx = np.concatenate([order[starts[s]:starts[s] + counts[s]] for s in sel])
        for j in range(len(cols)):
            draws[b, j] = safe_auc(Y[idx, j], P[idx, j])
    lo = np.nanpercentile(draws, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(draws, 100 * (1 - alpha / 2), axis=0)
    mean_draws = np.nanmean(draws, axis=1)
    out = {c: [float(lo[j]), float(hi[j])] for j, c in enumerate(cols)}
    out['_mean'] = [float(np.nanpercentile(mean_draws, 100 * alpha / 2)),
                    float(np.nanpercentile(mean_draws, 100 * (1 - alpha / 2)))]
    return out


def subgroup_auc(Y, P, ages, sexes, cols):
    ages = np.asarray(ages, dtype=float)
    sexes = np.asarray(sexes)
    groups = {
        'sex=Male': sexes == 'Male',
        'sex=Female': sexes == 'Female',
        'age<40': ages < 40,
        'age 40-64': (ages >= 40) & (ages < 65),
        'age>=65': ages >= 65,
    }
    out = {}
    for name, mask in groups.items():
        if mask.sum() < 50:
            continue
        aucs = {c: safe_auc(Y[mask, j], P[mask, j]) for j, c in enumerate(cols)}
        aucs['_mean'] = float(np.nanmean(list(aucs.values())))
        aucs['_n'] = int(mask.sum())
        out[name] = aucs
    return out


def markdown_table(metrics, ci, cols):
    rows = ['| Class | AUC (95% CI) | AUC certain-only | AUPRC | ECE | Prev |',
            '|---|---|---|---|---|---|']
    for c in cols + ['_mean']:
        m = metrics[c]
        name = 'MEAN' if c == '_mean' else c
        lo, hi = ci[c]
        prev = '' if c == '_mean' else f"{m['prevalence']:.3f}"
        rows.append(f"| {name} | {m['auc']:.3f} ({lo:.3f}-{hi:.3f}) | {m['auc_certain_only']:.3f} | "
                    f"{m['auprc']:.3f} | {m['ece']:.3f} | {prev} |")
    return '\n'.join(rows)
