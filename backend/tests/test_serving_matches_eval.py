"""
Acceptance test: the serving path matches the evaluation path.

Runs 50 images from the held-out patient-level test split through the same
code the API uses (gradcam.preprocess_image -> EnsemblePredictor.predict, on
CPU as in production). Labels are never read, so this does not "look at" test
performance.

Why this is two checks and not one exact comparison with the saved outputs:
the contrast step (albumentations CLAHE with clip_limit=3.0) draws a random
clip limit between 1 and 3 on every call. That is true in evaluation
(src/exp_data.build_transform) and in serving (src/dataset.get_transforms), so
the saved evaluation logits cannot be reproduced exactly by anyone, and the
same image does not score identically twice. Measured on these 50 images, a
re-run of the evaluation code itself differs from its own saved logits by
about 0.08 on average.

  1. Exact: with the random state fixed, the served score equals the
     evaluation pipeline's score (evaluation transform -> raw logits with
     zeros for age/sex -> per-class Platt). Covers preprocessing, zero
     demographics and calibration. The served weights are also checked to be
     the evaluated weights.
  2. Statistical: against the saved test logits, served scores agree on
     average and show no systematic shift.

Needs the CheXpert images, the training runs and the exported serving
checkpoints, none of which are in the repository, so it is skipped in CI.
Set CHEXPERT_ROOT if the dataset is not at the default location.

TorchXRayVision is replaced by a stub: it takes no part in the score, and
loading it needs a network download.
"""
import os

import numpy as np
import pytest
import torch

from src.models import serving

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DATASET = os.getenv('CHEXPERT_ROOT', r'D:\Datasets\CheXpert-v1.0-small')
_RUNS = {'efficientnet_b0': os.path.join(_ROOT, 'runs', 'final_effnet_v1'),
         'mobilenet_v2':    os.path.join(_ROOT, 'runs', 'final_mobilenet_v1')}
_PREDS = os.path.join(_ROOT, 'runs', 'eval', 'final_effnet_v1_test', 'preds.csv')
N_IMAGES = 50
EXACT_TOLERANCE = 1e-5        # same random state: must be the same number
MEAN_ABS_TOLERANCE = 0.03     # vs saved outputs: average gap in score
BIAS_TOLERANCE = 0.01         # vs saved outputs: average signed gap (systematic shift)


def _seed(i):
    import random
    random.seed(int(i))
    np.random.seed(int(i))


def _serving_paths():
    doc = serving.load_thresholds()
    if doc is None:
        return None
    v = doc['serving_version']
    d = os.path.join(_ROOT, 'checkpoints_serving', v)
    return (os.path.join(d, f'efficientnet_b0_{v}.pth'), os.path.join(d, f'mobilenet_v2_{v}.pth'))


def _missing():
    paths = _serving_paths() or ()
    needed = [_DATASET, _PREDS, *paths,
              *(os.path.join(r, f) for r in _RUNS.values() for f in ('test_logits.npz', 'calibration.json'))]
    return [p for p in needed if not os.path.exists(p)] or (['serving thresholds'] if not paths else [])


pytestmark = pytest.mark.skipif(bool(_missing()), reason='needs local CheXpert data, runs/ and serving checkpoints')


class _StubXRV:
    def predict(self, img_pil, disease_cols):
        return {d: None for d in disease_cols}


@pytest.fixture(scope='module')
def ensemble():
    import src.models.ensemble as ens
    original = ens.get_xrv_model
    ens.get_xrv_model = lambda device=None: _StubXRV()
    try:
        eff, mob = _serving_paths()
        yield ens.EnsemblePredictor(eff, mob, device=torch.device('cpu'))
    finally:
        ens.get_xrv_model = original


def _image_path(csv_path):
    return os.path.join(_DATASET, csv_path.replace('CheXpert-v1.0-small/', ''))


def _rows_and_paths():
    import pandas as pd
    preds = pd.read_csv(_PREDS, usecols=['Path', 'patient_id'])
    rows = np.linspace(0, len(preds) - 1, N_IMAGES).astype(int)   # spread over the whole split
    return preds, rows


def test_served_weights_are_the_evaluated_weights(ensemble):
    for key, model in (('efficientnet_b0', ensemble.efficientnet), ('mobilenet_v2', ensemble.mobilenet)):
        best = torch.load(os.path.join(_RUNS[key], 'best.pth'), map_location='cpu', weights_only=False)
        served = model.state_dict()
        assert set(served) == set(best['model_state_dict'])
        assert all(torch.equal(served[k].cpu(), v) for k, v in best['model_state_dict'].items()), key


def test_serving_equals_evaluation_pipeline_on_50_test_images(ensemble):
    """Exact check: same random state -> same score as the evaluation code path."""
    import json
    from PIL import Image
    from src.dataset import DISEASE_COLS
    from src.exp_data import build_transform
    from src.gradcam import preprocess_image

    preds, rows = _rows_and_paths()
    eval_transform = build_transform(train=False, img_size=224, clahe='fixed')
    cals = {}
    for key, run in _RUNS.items():
        with open(os.path.join(run, 'calibration.json'), encoding='utf-8') as f:
            cals[key] = json.load(f)
    models = {'efficientnet_b0': ensemble.efficientnet, 'mobilenet_v2': ensemble.mobilenet}
    assert ensemble.final_mode and ensemble.image_only

    worst = 0.0
    for i in rows:
        path = _image_path(preds['Path'][i])

        _seed(i)
        tensor, _, img_pil = preprocess_image(path)
        # Deliberately not the defaults: age and sex must have no effect on the score.
        served = {p['disease']: p for p in ensemble.predict(img_pil, tensor, age=83, sex='Male')}

        _seed(i)
        x = eval_transform(image=np.array(Image.open(path).convert('RGB')))['image'].unsqueeze(0)
        want = {}
        for key, model in models.items():
            with torch.no_grad():
                logits = model(x, torch.zeros(1, 2)).numpy()[0]      # as evaluated: zeros for age/sex
            want[key] = serving.apply_platt(logits, cals[key]['a'], cals[key]['b'])

        for j, disease in enumerate(DISEASE_COLS):
            p = served[disease]
            for key in models:
                diff = abs(p['model_scores'][key] - want[key][j])
                worst = max(worst, diff)
                assert diff < EXACT_TOLERANCE, f'{disease} {key} row {i}: served {p["model_scores"][key]:.6f}, evaluation path {want[key][j]:.6f}'
            mean = (want['efficientnet_b0'][j] + want['mobilenet_v2'][j]) / 2
            assert p['probability'] == pytest.approx(mean, abs=EXACT_TOLERANCE)
            assert p['threshold'] == pytest.approx(ensemble.thresholds[disease])
            assert p['positive'] == (p['probability'] >= ensemble.thresholds[disease])
            assert p['n_models_used'] == 2
    print(f'\n[exact] largest |served - evaluation path| over {N_IMAGES} images x 5 classes x 2 models: {worst:.2e}')


def test_serving_agrees_with_saved_test_outputs_on_average(ensemble):
    """Statistical check against runs/final_*_v1/test_logits.npz (random contrast step, see module docstring)."""
    import json
    from src.dataset import DISEASE_COLS
    from src.gradcam import preprocess_image

    preds, rows = _rows_and_paths()
    saved = {}
    for key, run in _RUNS.items():
        z = np.load(os.path.join(run, 'test_logits.npz'), allow_pickle=True)
        assert list(z['patient_id']) == list(preds['patient_id'])   # same row order as preds.csv
        with open(os.path.join(run, 'calibration.json'), encoding='utf-8') as f:
            cal = json.load(f)
        saved[key] = serving.apply_platt(z['logits'][rows], cal['a'], cal['b'])

    got = {key: np.zeros((N_IMAGES, len(DISEASE_COLS))) for key in _RUNS}
    for n, i in enumerate(rows):
        _seed(1000 + i)
        tensor, _, img_pil = preprocess_image(_image_path(preds['Path'][i]))
        out = {p['disease']: p for p in ensemble.predict(img_pil, tensor)}
        for key in _RUNS:
            got[key][n] = [out[d]['model_scores'][key] for d in DISEASE_COLS]

    for key in _RUNS:
        gap = got[key] - saved[key]
        print(f'\n[saved outputs] {key}: mean |gap| {np.abs(gap).mean():.4f}, mean signed gap {gap.mean():+.4f}, largest {np.abs(gap).max():.4f}')
        assert np.abs(gap).mean() < MEAN_ABS_TOLERANCE
        assert abs(gap.mean()) < BIAS_TOLERANCE


def test_age_and_sex_do_not_change_final_model_scores(ensemble):
    import pandas as pd
    from src.gradcam import preprocess_image
    path = _image_path(pd.read_csv(_PREDS, usecols=['Path'], nrows=1)['Path'][0])
    tensor, _, img_pil = preprocess_image(path)
    a = {p['disease']: p['probability'] for p in ensemble.predict(img_pil, tensor, age=20, sex='Female')}
    b = {p['disease']: p['probability'] for p in ensemble.predict(img_pil, tensor, age=90, sex='Male')}
    assert a == pytest.approx(b, abs=1e-9)
