"""
Tests for serving the final (image-only, per-class calibrated) models.

Covers the three ways the old serving path did not match how the final
models were trained and evaluated:
  1. calibration  - per-class Platt on RAW logits, not global temperature
  2. demographics - zeros for age/sex (the models were trained image-only)
  3. thresholds   - per-class review thresholds chosen on validation, not 0.5

No real model weights are loaded here; the end-to-end check against saved
evaluation outputs is tests/test_serving_matches_eval.py.
"""
import json

import numpy as np
import pytest
import torch

from src.models import serving
from src.models.ensemble import EnsemblePredictor


# ── 1. Calibration ────────────────────────────────────────────────

def test_apply_platt_is_sigmoid_of_a_times_logit_plus_b():
    logits = np.array([[0.0, 2.0], [-1.0, 0.5]])
    a, b = [1.0, 0.5], [0.0, -1.0]
    expected = 1 / (1 + np.exp(-(logits * np.array(a) + np.array(b))))
    assert np.allclose(serving.apply_platt(logits, a, b), expected)


def test_apply_platt_rejects_wrong_number_of_classes():
    with pytest.raises(ValueError):
        serving.apply_platt(np.zeros((1, 5)), [1.0, 1.0], [0.0, 0.0])


class _StubModel(torch.nn.Module):
    """Returns fixed raw logits and records the demographics it was given."""
    def __init__(self, logits):
        super().__init__()
        self._logits = torch.tensor([logits], dtype=torch.float32)
        self.seen_demographics = None

    def forward(self, x, demographics):
        self.seen_demographics = demographics.clone()
        return self._logits

    def forward_calibrated(self, x, demographics):
        raise AssertionError('temperature path must not be used when Platt calibration is present')


def test_model_probs_use_platt_on_raw_logits_when_calibration_present():
    model = _StubModel([0.0, 2.0])
    cal = {'method': 'platt', 'a': [1.0, 0.5], 'b': [-2.0, 0.0]}
    probs = EnsemblePredictor.model_probs(
        model, torch.zeros(1, 3, 8, 8), torch.zeros(1, 2), torch.device('cpu'), calibration=cal)
    assert probs == pytest.approx([1 / (1 + np.exp(2.0)), 1 / (1 + np.exp(-1.0))], abs=1e-6)


def test_model_probs_fall_back_to_temperature_path_for_legacy_checkpoints():
    class _Legacy(torch.nn.Module):
        def forward_calibrated(self, x, demographics):
            return torch.tensor([[0.0, 0.0]])
    probs = EnsemblePredictor.model_probs(
        _Legacy(), torch.zeros(1, 3, 8, 8), torch.zeros(1, 2), torch.device('cpu'), calibration=None)
    assert probs == pytest.approx([0.5, 0.5])


# ── 2. Demographics ───────────────────────────────────────────────

def test_image_only_models_get_zero_demographics_whatever_the_user_entered():
    demo = serving.demographics_tensor(image_only=True, age=83, sex='Male')
    assert demo.shape == (2,)
    assert torch.equal(demo, torch.zeros(2))


def test_legacy_models_still_get_encoded_age_and_sex():
    demo = serving.demographics_tensor(image_only=False, age=50, sex='Male')
    assert demo.tolist() == pytest.approx([0.5, 1.0])


# ── 3. Thresholds ─────────────────────────────────────────────────

def test_choose_threshold_is_highest_threshold_meeting_target_sensitivity():
    # 5 positives scored 0.9 0.8 0.7 0.6 0.2 ; target 0.8 -> need 4 of 5 -> threshold 0.6
    probs = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.65, 0.3, 0.1, 0.05, 0.5])
    labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    out = serving.choose_threshold(probs, labels, target_sensitivity=0.8)
    assert out['threshold'] == pytest.approx(0.6)
    assert out['sensitivity'] == pytest.approx(0.8)
    assert out['specificity'] == pytest.approx(0.8)   # one negative (0.65) is at or above 0.6


def test_choose_threshold_needs_positives():
    with pytest.raises(ValueError):
        serving.choose_threshold(np.array([0.1, 0.2]), np.array([0, 0]), 0.8)


def test_aggregate_scores_ignores_reference_model_when_scored_models_given():
    scores = {'efficientnet_b0': 0.20, 'mobilenet_v2': 0.30, 'torchxrayvision': 0.95}
    out = EnsemblePredictor.aggregate_scores(
        'Consolidation', scores, threshold=0.22,
        scored_models=('efficientnet_b0', 'mobilenet_v2'))
    assert out['probability'] == pytest.approx(0.25)
    assert out['disagreement'] == pytest.approx(0.10)
    assert out['n_models_used'] == 2
    assert out['positive'] is True                      # 0.25 >= per-class 0.22
    assert out['threshold'] == pytest.approx(0.22)
    assert out['model_scores']['torchxrayvision'] == 0.95   # still shown, not averaged
    assert out['scored_models'] == ['efficientnet_b0', 'mobilenet_v2']


def test_aggregate_scores_weights_default_equal_and_can_be_set():
    scores = {'efficientnet_b0': 0.2, 'mobilenet_v2': 0.6, 'torchxrayvision': None}
    out = EnsemblePredictor.aggregate_scores(
        'Edema', scores, threshold=0.5, scored_models=('efficientnet_b0', 'mobilenet_v2'),
        weights={'efficientnet_b0': 0.75, 'mobilenet_v2': 0.25})
    assert out['probability'] == pytest.approx(0.3)


def test_aggregate_scores_fails_if_a_scored_model_is_missing():
    scores = {'efficientnet_b0': 0.2, 'mobilenet_v2': None, 'torchxrayvision': 0.9}
    with pytest.raises(ValueError):
        EnsemblePredictor.aggregate_scores(
            'Edema', scores, scored_models=('efficientnet_b0', 'mobilenet_v2'))


# ── Serving mode: checkpoints and thresholds must belong together ──

def _final_ckpt(version='v-test'):
    return {'inputs': ['image'], 'serving_version': version,
            'calibration': {'method': 'platt', 'a': [1.0] * 5, 'b': [0.0] * 5}}


def _thresholds(version='v-test'):
    classes = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']
    return {'serving_version': version, 'target_sensitivity': 0.8,
            'scored_models': ['efficientnet_b0', 'mobilenet_v2'],
            'weights': {'efficientnet_b0': 0.5, 'mobilenet_v2': 0.5},
            'classes': {c: {'threshold': 0.1 * (i + 1)} for i, c in enumerate(classes)}}


def test_final_mode_when_both_checkpoints_and_thresholds_match():
    mode = serving.resolve_serving_mode(_final_ckpt(), _final_ckpt(), _thresholds())
    assert mode['final'] is True
    assert mode['serving_version'] == 'v-test'
    assert mode['thresholds']['Consolidation'] == pytest.approx(0.3)
    assert mode['scored_models'] == ('efficientnet_b0', 'mobilenet_v2')


def test_legacy_mode_when_neither_checkpoint_is_final():
    mode = serving.resolve_serving_mode({'temperature': 1.1}, {'temperature': 1.05}, _thresholds())
    assert mode['final'] is False
    assert mode['thresholds'] is None and mode['scored_models'] is None


def test_mixed_checkpoints_are_refused():
    with pytest.raises(ValueError, match='mix'):
        serving.resolve_serving_mode(_final_ckpt(), {'temperature': 1.1}, _thresholds())


def test_final_checkpoints_without_matching_thresholds_are_refused():
    with pytest.raises(ValueError, match='threshold'):
        serving.resolve_serving_mode(_final_ckpt(), _final_ckpt(), None)
    with pytest.raises(ValueError, match='version'):
        serving.resolve_serving_mode(_final_ckpt(), _final_ckpt(), _thresholds('other'))
    with pytest.raises(ValueError, match='version'):
        serving.resolve_serving_mode(_final_ckpt('a'), _final_ckpt('b'), _thresholds('a'))


def test_load_thresholds_returns_none_when_file_absent(tmp_path):
    assert serving.load_thresholds(str(tmp_path / 'nope.json')) is None
    p = tmp_path / 't.json'
    p.write_text(json.dumps(_thresholds()))
    assert serving.load_thresholds(str(p))['serving_version'] == 'v-test'


# ── Flag status comes from the prediction, not a hard-coded 0.5 ────

def test_is_flagged_uses_the_stored_positive_field():
    assert serving.is_flagged({'probability': 0.12, 'positive': True}) is True
    assert serving.is_flagged({'probability': 0.70, 'positive': False}) is False


def test_is_flagged_falls_back_to_half_for_old_stored_scans():
    assert serving.is_flagged({'probability': 0.6}) is True
    assert serving.is_flagged({'probability': 0.4}) is False


def test_rule_based_report_follows_per_class_flags(monkeypatch):
    from src.report import build_report, format_report_text
    monkeypatch.delenv('GROQ_API_KEY', raising=False)   # rule-based path, no network
    preds = [
        {'disease': 'Consolidation', 'probability': 0.12, 'positive': True},
        {'disease': 'Edema',         'probability': 0.60, 'positive': False},
    ]
    report = build_report(preds)
    assert 'consolidation' in report['findings'].lower()
    assert 'edema' not in report['findings'].lower()

    lines = [l for l in format_report_text(report).splitlines() if 'Consolidation' in l or 'Edema' in l]
    status = {('Consolidation' if 'Consolidation' in l else 'Edema'): l.split()[0] for l in lines[:2]}
    assert status == {'Consolidation': 'POSITIVE', 'Edema': 'negative'}


# ── Startup guard: MODEL_VERSION must name the loaded checkpoints ──

def test_model_version_must_match_final_checkpoints():
    serving.check_model_version('v1', 'v1')
    with pytest.raises(RuntimeError, match='MODEL_VERSION'):
        serving.check_model_version('v1', 'v0')


def test_legacy_checkpoints_only_warn(capsys):
    serving.check_model_version(None, 'legacy-tag')
    assert 'legacy' in capsys.readouterr().out


def test_legacy_checkpoints_under_the_final_version_are_refused(tmp_path):
    """A rollback that changes only the checkpoint paths must not cache
    legacy results under the final models' version."""
    p = tmp_path / 't.json'
    p.write_text(json.dumps(_thresholds('final-tag')))
    with pytest.raises(RuntimeError, match='legacy'):
        serving.check_model_version(None, 'final-tag', thresholds_path=str(p))
    serving.check_model_version(None, 'legacy-tag', thresholds_path=str(p))


def test_thresholds_missing_a_class_are_refused_at_startup():
    eff = dict(_final_ckpt(), disease_cols=['Atelectasis', 'Pneumonia'])
    with pytest.raises(ValueError, match='Pneumonia'):
        serving.resolve_serving_mode(eff, _final_ckpt(), _thresholds())


def test_rounded_threshold_never_loses_the_boundary_positive():
    probs = np.array([0.9, 0.1234567, 0.05])
    labels = np.array([1, 1, 0])
    out = serving.choose_threshold(probs, labels, target_sensitivity=1.0, decimals=6)
    assert out['threshold'] == pytest.approx(0.123456)       # rounded down, not to 0.123457
    assert out['sensitivity'] == 1.0


def test_choose_threshold_without_negatives_reports_no_specificity():
    out = serving.choose_threshold(np.array([0.9, 0.8]), np.array([1, 1]), 0.5)
    assert out['specificity'] is None


def test_llm_prediction_block_states_review_status_per_disease():
    from src import report
    block = report._build_prediction_block([
        {'disease': 'Consolidation', 'probability': 0.12, 'positive': True, 'disagreement': 0.02},
        {'disease': 'Edema', 'probability': 0.20, 'positive': False, 'disagreement': 0.02},
    ], spatial_data={'Consolidation': {'activated_regions': ['lower left lung zone'], 'laterality': 'left'},
                     'Edema': {'activated_regions': ['central mediastinum'], 'laterality': 'bilateral'}})
    cons, edema = block.splitlines()
    assert f'status={report.STATUS_FLAGGED}' in cons and report.TIER_BORDERLINE in cons
    assert 'gradcam_zones=[lower left lung zone]' in cons        # zones for a flagged low score
    assert f'status={report.STATUS_BELOW}' in edema and 'gradcam_zones' not in edema


def test_llm_prompt_rules_do_not_mention_a_fixed_50_percent():
    import inspect
    from src import report
    source = inspect.getsource(report.generate_llm_report)
    assert '>=50%' not in source and '<50%' not in source
    assert 'status={STATUS_FLAGGED}' in source and 'status={STATUS_BELOW}' in source


def test_committed_thresholds_file_matches_backend_model_version():
    """The thresholds shipped in the repo must be for the version the backend serves."""
    from app.config import MODEL_VERSION
    doc = serving.load_thresholds()
    assert doc is not None, 'src/models/serving_thresholds.json is missing'
    assert doc['serving_version'] == MODEL_VERSION
    assert set(doc['classes']) == {'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion'}
    assert all(0.0 < c['threshold'] < 1.0 for c in doc['classes'].values())


# ── Report wording never contradicts the review flag ──────────────

def test_flagged_low_score_gets_tentative_wording_not_negative():
    from src import report
    assert report._tier_for({'probability': 0.12, 'positive': True}) == report.TIER_BORDERLINE


def test_unflagged_finding_gets_negative_wording_whatever_the_score():
    from src import report
    assert report._tier_for({'probability': 0.70, 'positive': False}) == report.TIER_NEGATIVE


def test_stronger_wording_still_needs_the_same_scores():
    from src import report
    assert report._tier_for({'probability': 0.70, 'positive': True}) == report.TIER_SUGGESTIVE
    assert report._tier_for({'probability': 0.85, 'positive': True}) == report.TIER_CONSISTENT


def test_predictions_without_a_flag_keep_score_only_bands():
    from src import report
    assert report._tier_for({'probability': 0.55}) == report.TIER_BORDERLINE
    assert report._tier_for({'probability': 0.12}) == report.TIER_NEGATIVE


def test_rule_impression_for_a_low_score_flag_is_tentative(monkeypatch):
    from src import report
    monkeypatch.delenv('GROQ_API_KEY', raising=False)
    out = report.build_report([{'disease': 'Consolidation', 'probability': 0.12, 'positive': True}])
    assert report.TIER_BORDERLINE in out['impression']
    assert report.TIER_NEGATIVE not in out['impression']


# ── Split decisions: models on opposite sides of the review threshold ──
# After calibration the two models rarely differ by 0.30+ (under 1% of
# validation scores), but on 8-14% of scores per condition one model is above
# the threshold and the other below. That is the disagreement worth showing.

_TWO = ('efficientnet_b0', 'mobilenet_v2')


def test_split_decision_when_models_fall_on_opposite_sides_of_the_threshold():
    scores = {'efficientnet_b0': 0.04, 'mobilenet_v2': 0.09, 'torchxrayvision': 0.9}
    out = EnsemblePredictor.aggregate_scores('Consolidation', scores, threshold=0.06, scored_models=_TWO)
    assert out['split_decision'] is True
    assert out['disagreement'] == pytest.approx(0.05)     # small gap, still a split


def test_no_split_when_both_models_are_on_the_same_side():
    above = EnsemblePredictor.aggregate_scores(
        'Edema', {'efficientnet_b0': 0.40, 'mobilenet_v2': 0.70, 'torchxrayvision': None}, 0.33, scored_models=_TWO)
    below = EnsemblePredictor.aggregate_scores(
        'Edema', {'efficientnet_b0': 0.10, 'mobilenet_v2': 0.30, 'torchxrayvision': 0.9}, 0.33, scored_models=_TWO)
    assert above['split_decision'] is False and below['split_decision'] is False


def test_reference_model_cannot_cause_a_split():
    scores = {'efficientnet_b0': 0.10, 'mobilenet_v2': 0.12, 'torchxrayvision': 0.95}
    out = EnsemblePredictor.aggregate_scores('Edema', scores, threshold=0.33, scored_models=_TWO)
    assert out['split_decision'] is False


def test_llm_prediction_block_marks_split_decisions():
    from src import report
    block = report._build_prediction_block([
        {'disease': 'Consolidation', 'probability': 0.065, 'positive': True, 'disagreement': 0.05, 'split_decision': True},
        {'disease': 'Edema', 'probability': 0.10, 'positive': False, 'disagreement': 0.02, 'split_decision': False},
    ])
    cons, edema = block.splitlines()
    assert 'MODELS SPLIT' in cons and 'MODELS SPLIT' not in edema


def test_final_mode_exposes_validation_figures_for_each_threshold():
    t = _thresholds()
    t['classes']['Edema'].update(sensitivity=0.8, specificity=0.736)
    mode = serving.resolve_serving_mode(_final_ckpt(), _final_ckpt(), t)
    assert mode['threshold_stats']['Edema'] == {'sensitivity': 0.8, 'specificity': 0.736}
    assert mode['threshold_stats']['Atelectasis'] == {'sensitivity': None, 'specificity': None}


# ── Written summary must not contradict the page ──
# Wording follows the vault note "04 Copy and Safety Language": never a
# verdict of "normal", and a split between models is always stated.

def _rule_report(preds, monkeypatch):
    from src import report
    monkeypatch.setattr(report, 'generate_llm_report', lambda *a, **k: None)
    return report.build_report(preds)


def _pred(disease, prob, positive, split):
    return {'disease': disease, 'probability': prob, 'positive': positive, 'threshold': 0.3,
            'disagreement': 0.05, 'split_decision': split}


def test_nothing_flagged_summary_never_says_normal(monkeypatch):
    rep = _rule_report([_pred('Edema', 0.1, False, False)], monkeypatch)
    text = (rep['findings'] + ' ' + rep['impression']).lower()
    for banned in ('normal', 'clear', 'no significant', 'no disease'):
        assert banned not in text, banned
    assert 'does not rule out disease' in text
    assert 'does not assess other conditions' in text


def test_split_below_threshold_is_stated_in_the_summary(monkeypatch):
    rep = _rule_report([_pred('Atelectasis', 0.27, False, True), _pred('Edema', 0.1, False, False)], monkeypatch)
    assert 'Atelectasis' in rep['findings'] and 'did not agree' in rep['findings']
    assert 'Edema' not in rep['findings']
    assert rep['all_predictions'][0]['split_decision'] is True
    assert rep['all_predictions'][1]['split_decision'] is False


def test_split_note_is_added_even_when_the_llm_wrote_the_summary(monkeypatch):
    from src import report
    monkeypatch.setattr(report, 'generate_llm_report', lambda *a, **k: {
        'findings': 'LLM text.', 'impression': 'LLM impression.', 'recommendations': ['x']})
    rep = report.build_report([_pred('Consolidation', 0.07, True, True)])
    assert rep['findings'].startswith('LLM text.')
    assert 'Consolidation' in rep['findings'] and 'did not agree' in rep['findings']


def test_no_split_note_when_models_agree(monkeypatch):
    rep = _rule_report([_pred('Edema', 0.6, True, False)], monkeypatch)
    assert 'did not agree' not in rep['findings']
