"""
Build the files the backend serves from two finished training runs.

For each run (runs/<name>/best.pth + calibration.json from src/calibrate.py) it
writes one serving checkpoint that carries the weights, the per-class Platt
calibration and a version string. It then chooses one review threshold per
class on the VALIDATION split, at a fixed sensitivity, for the equal-weight
average of the two calibrated models, and writes
src/models/serving_thresholds.json (small, committed, copied into the image
with src/).

The test split is never read here.

  python -m src.export_serving --efficientnet-run runs/final_effnet_v1 ^
      --mobilenet-run runs/final_mobilenet_v1 --version final-v1-2026-10-19

Outputs:
  checkpoints_serving/<version>/efficientnet_b0_<version>.pth
  checkpoints_serving/<version>/mobilenet_v2_<version>.pth
  src/models/serving_thresholds.json
"""
import argparse
import json
import os

import numpy as np

from src.models import serving

MODEL_KEYS = {'efficientnet': 'efficientnet_b0', 'mobilenet': 'mobilenet_v2'}


def _load_run(run_dir):
    import torch
    ckpt = torch.load(os.path.join(run_dir, 'best.pth'), map_location='cpu', weights_only=False)
    with open(os.path.join(run_dir, 'calibration.json'), encoding='utf-8') as f:
        cal = json.load(f)
    val = np.load(os.path.join(run_dir, 'val_logits.npz'), allow_pickle=True)
    if cal['method'] != 'platt':
        raise ValueError(f'{run_dir}: expected per-class Platt calibration, found {cal["method"]}')
    if list(cal['classes']) != list(ckpt['disease_cols']):
        raise ValueError(f'{run_dir}: calibration classes do not match the checkpoint')
    if ckpt.get('inputs') != ['image']:
        raise ValueError(f'{run_dir}: not an image-only run (inputs={ckpt.get("inputs")})')
    return ckpt, cal, val


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--efficientnet-run', required=True)
    ap.add_argument('--mobilenet-run', required=True)
    ap.add_argument('--version', required=True, help='serving version; must equal MODEL_VERSION in the backend')
    ap.add_argument('--sensitivity', type=float, default=0.80, help='target sensitivity on validation')
    ap.add_argument('--out-dir', default='checkpoints_serving')
    ap.add_argument('--thresholds-out', default=serving.THRESHOLDS_FILE)
    a = ap.parse_args()

    import torch
    runs = {'efficientnet': _load_run(a.efficientnet_run), 'mobilenet': _load_run(a.mobilenet_run)}
    classes = list(runs['efficientnet'][0]['disease_cols'])

    # Both runs must have been scored on the same validation images in the same order.
    v_e, v_m = runs['efficientnet'][2], runs['mobilenet'][2]
    if classes != list(runs['mobilenet'][0]['disease_cols']):
        raise ValueError('the two runs have different classes')
    if not (np.array_equal(v_e['labels'], v_m['labels'])
            and np.array_equal(v_e['patient_id'], v_m['patient_id'])):
        raise ValueError('the two runs were not scored on the same validation rows')

    out_dir = os.path.join(a.out_dir, a.version)
    os.makedirs(out_dir, exist_ok=True)
    probs = {}
    for name, (ckpt, cal, val) in runs.items():
        key = MODEL_KEYS[name]
        if ckpt['model_type'] != name:
            raise ValueError(f'{name} run holds a {ckpt["model_type"]} model')
        calibration = {'method': 'platt', 'a': cal['a'], 'b': cal['b']}
        path = os.path.join(out_dir, f'{key}_{a.version}.pth')
        torch.save({
            'model_state_dict': ckpt['model_state_dict'],
            'model_type':       name,
            'disease_cols':     classes,
            'inputs':           ['image'],
            'calibration':      calibration,
            'serving_version':  a.version,
            'source':           {'run': os.path.basename(os.path.normpath(a.efficientnet_run if name == 'efficientnet'
                                                                           else a.mobilenet_run)),
                                 'epoch': ckpt.get('epoch'), 'val_auc': ckpt.get('val_auc')},
        }, path)
        probs[key] = serving.apply_platt(val['logits'], cal['a'], cal['b'])
        print(f'wrote {path}')

    scored = list(serving.SCORED_MODELS)
    weights = {m: 1.0 / len(scored) for m in scored}
    avg = sum(weights[m] * probs[m] for m in scored)
    labels = v_e['labels']

    per_class = {}
    print(f'\nthresholds on validation ({len(labels)} images), target sensitivity {a.sensitivity:.2f}')
    print('| Class | Threshold | Sensitivity | Specificity | Prevalence |\n|---|---|---|---|---|')
    for j, c in enumerate(classes):
        t = serving.choose_threshold(avg[:, j], labels[:, j], a.sensitivity, decimals=6)
        t['prevalence'] = float((labels[:, j] > 0.5).mean())
        per_class[c] = {k: (None if v is None else round(v, 6)) for k, v in t.items()}
        print(f"| {c} | {t['threshold']:.4f} | {t['sensitivity']:.3f} | {(t['specificity'] if t['specificity'] is not None else float('nan')):.3f} | {t['prevalence']:.3f} |")

    doc = {
        'serving_version':    a.version,
        'target_sensitivity': a.sensitivity,
        'chosen_on':          {'split': 'val', 'images': int(len(labels)),
                               'patients': int(len(set(v_e['patient_id'].tolist()))),
                               'labels': 'CheXpert automated labels, uncertain mapped by the ones_zeros policy'},
        'scored_models':      scored,
        'weights':            weights,
        'reference_models':   ['torchxrayvision'],
        'classes':            per_class,
        'note': ('A finding is flagged for review when the average calibrated score of the scored models '
                 'is at or above its threshold. Sensitivity and specificity are validation figures '
                 'against CheXpert labels, not clinical accuracy.'),
    }
    with open(a.thresholds_out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(doc, f, indent=2)
        f.write('\n')
    print(f'\nwrote {a.thresholds_out}')


if __name__ == '__main__':
    main()
