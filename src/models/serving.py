"""
Serving rules for the final models (image-only, per-class calibrated).

The final EfficientNet-B0 and MobileNetV2 runs (runs/final_*_v1) differ from
the legacy checkpoints in three ways that the serving path must respect:

  1. Calibration is per-class Platt scaling fitted on the validation split,
     applied to the model's RAW logits:  p = sigmoid(a * logit + b).
     The global temperature stored in the model does not fix calibration
     (validation ECE stays about 0.16-0.18) and is not used.
  2. The models were trained with zeros in place of age and sex, so they must
     be served with zeros. Age and sex remain report context only.
  3. After calibration a score tracks how common the label is in CheXpert
     (Consolidation is about 7%), so a fixed 0.5 cut-off would almost never
     flag the rarer findings. Each class has its own review threshold, chosen
     on the validation split at a fixed sensitivity.

Everything here is plain numpy/json so it can be unit-tested without loading
model weights. `demographics_tensor` is the only function that needs torch.

A "final" serving checkpoint is written by src/export_serving.py and carries:
  inputs == ['image'], calibration == {'method': 'platt', 'a': [...], 'b': [...]},
  serving_version == the version string in src/models/serving_thresholds.json
"""
import json
import os

import numpy as np

# Models whose calibrated scores are averaged into the shown score and the flag.
# TorchXRayVision is deliberately not in this list: it was trained on CheXpert,
# its scores are on a different scale, and no validation outputs were saved for
# it, so it cannot be calibrated or weighted honestly. It is still returned in
# `model_scores` as a reference opinion.
SCORED_MODELS = ('efficientnet_b0', 'mobilenet_v2')

DEFAULT_THRESHOLD = 0.5
THRESHOLDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'serving_thresholds.json')


def apply_platt(logits, a, b):
    """Per-class Platt scaling on raw logits. logits: (..., n_classes)."""
    z = np.asarray(logits, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or z.shape[-1] != a.shape[0]:
        raise ValueError(f'calibration has {a.shape[0]} classes but logits have {z.shape[-1]}')
    return 1.0 / (1.0 + np.exp(-(z * a + b)))


def demographics_tensor(image_only: bool, age: float, sex: str):
    """What the model receives for age/sex: zeros if it was trained image-only."""
    import torch
    from src.dataset import encode_demographics
    if image_only:
        return torch.zeros(2, dtype=torch.float32)
    return encode_demographics(age=age, sex=sex)


def choose_threshold(probs, labels, target_sensitivity: float, decimals: int = None) -> dict:
    """
    Highest threshold whose sensitivity (flag when prob >= threshold) is at
    least `target_sensitivity`. Returns the threshold with the sensitivity and
    specificity it gives on the same data.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels) > 0.5
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0:
        raise ValueError('cannot choose a threshold without positive examples')
    if not 0.0 < target_sensitivity <= 1.0:
        raise ValueError('target_sensitivity must be in (0, 1]')

    pos_sorted = np.sort(probs[labels])[::-1]             # descending
    need = int(np.ceil(target_sensitivity * n_pos - 1e-9))  # positives that must be flagged
    threshold = float(pos_sorted[max(need, 1) - 1])
    if decimals is not None:
        # Round DOWN: rounding up could push the threshold above the boundary
        # positive and drop sensitivity below the target.
        threshold = float(np.floor(threshold * 10 ** decimals) / 10 ** decimals)

    flagged = probs >= threshold
    sensitivity = float((flagged & labels).sum() / n_pos)
    specificity = float((~flagged & ~labels).sum() / n_neg) if n_neg else None
    return {'threshold': threshold, 'sensitivity': sensitivity, 'specificity': specificity}


def load_thresholds(path: str = None):
    """The thresholds file as a dict, or None if it does not exist."""
    path = path or THRESHOLDS_FILE
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _is_final(ckpt: dict) -> bool:
    return bool(ckpt.get('calibration')) and ckpt.get('inputs') == ['image']


def resolve_serving_mode(efficientnet_ckpt: dict, mobilenet_ckpt: dict, thresholds) -> dict:
    """
    Decide how the two loaded checkpoints must be served, and refuse
    combinations that would give scores nobody evaluated.

    final  : both checkpoints are final serving checkpoints of the same
             version and the thresholds file is for that version.
    legacy : neither is (old temperature-scaled checkpoints) -> previous
             behaviour: all models averaged, 0.5 threshold. Kept so a rollback
             to the old checkpoints still starts.
    """
    eff_final, mob_final = _is_final(efficientnet_ckpt), _is_final(mobilenet_ckpt)
    if eff_final != mob_final:
        raise ValueError('refusing to mix a final serving checkpoint with a legacy one')
    if not eff_final:
        return {'final': False, 'serving_version': None, 'thresholds': None,
                'threshold_stats': None, 'scored_models': None, 'weights': None}

    v_eff = efficientnet_ckpt.get('serving_version')
    v_mob = mobilenet_ckpt.get('serving_version')
    if not v_eff or v_eff != v_mob:
        raise ValueError(f'checkpoint serving version mismatch: {v_eff!r} vs {v_mob!r}')
    if thresholds is None:
        raise ValueError('final serving checkpoints need the per-class thresholds file')
    if thresholds.get('serving_version') != v_eff:
        raise ValueError(f"thresholds are for version {thresholds.get('serving_version')!r}, "
                         f'checkpoints are version {v_eff!r}')

    need = list(efficientnet_ckpt.get('disease_cols') or [])
    missing = [c for c in need if c not in thresholds.get('classes', {})]
    if missing:
        raise ValueError(f"thresholds file has no threshold for: {', '.join(missing)}")

    scored = tuple(thresholds['scored_models'])
    weights = thresholds.get('weights') or {m: 1.0 / len(scored) for m in scored}
    return {
        'final': True,
        'serving_version': v_eff,
        'thresholds': {c: float(v['threshold']) for c, v in thresholds['classes'].items()},
        'threshold_stats': {c: {'sensitivity': v.get('sensitivity'), 'specificity': v.get('specificity')}
                            for c, v in thresholds['classes'].items()},
        'scored_models': scored,
        'weights': {m: float(weights[m]) for m in scored},
    }


def is_flagged(prediction: dict) -> bool:
    """
    Whether a prediction is above its review threshold. Uses the flag computed
    at inference time (per-class threshold); scans stored before that field
    existed fall back to the old fixed 0.5.
    """
    if 'positive' in prediction:
        return bool(prediction['positive'])
    return prediction['probability'] >= DEFAULT_THRESHOLD


def check_model_version(serving_version, model_version: str, thresholds_path: str = None) -> None:
    """
    Startup guard. Final serving checkpoints carry their version; the backend's
    MODEL_VERSION (cache key, stored with every scan) must name the same one.
    Legacy checkpoints carry none, so only a warning is possible there.
    """
    if serving_version is None:
        # A rollback that changes only the checkpoint paths would otherwise
        # cache legacy results under the final models' version.
        final = load_thresholds(thresholds_path)
        if final and final.get('serving_version') == model_version:
            raise RuntimeError(f"legacy checkpoints loaded but MODEL_VERSION is {model_version!r}, "
                               f"the final models' version. Set MODEL_VERSION to the legacy tag.")
        print(f"[serving] WARNING: legacy checkpoints loaded; MODEL_VERSION is {model_version!r}. "
              f"Make sure it names these checkpoints.")
        return
    if serving_version != model_version:
        raise RuntimeError(f"MODEL_VERSION is {model_version!r} but the loaded checkpoints are "
                           f"version {serving_version!r}")
