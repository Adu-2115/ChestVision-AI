"""
Save this as: backend/tests/conftest.py

Ensures `src` and `app` are importable when running pytest, matching the
same PYTHONPATH setup used at runtime (PYTHONPATH=/app in Docker,
$env:PYTHONPATH = "D:\\Projects\\ChestVision-AI" locally on Windows).
"""
import os
import sys

# Walk up from this file to find the project root (parent of backend/)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.dirname(_THIS_DIR)
_PROJECT_ROOT = os.path.dirname(_BACKEND_DIR)

for _path in (_PROJECT_ROOT, _BACKEND_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)


import threading
import pytest


class _FakeModelService:
    """
    Controllable fake for app.main.model_service. run_inference() blocks
    on a threading.Event the test controls (to deterministically simulate
    "inference in progress" without real sleeps), then returns a minimal
    valid results dict shaped like the real ModelService.run_inference's
    return value.
    """
    def __init__(self):
        self.started_event = threading.Event()  # set when run_inference begins
        self.release_event = threading.Event()   # test sets this to let run_inference return
        self.should_raise = False

    def run_inference(self, image_path, age=60.0, sex='Unknown', threshold=0.5):
        self.started_event.set()
        self.release_event.wait(timeout=10)
        if self.should_raise:
            raise RuntimeError("simulated inference failure")
        return {
            'predictions': [{'disease': 'Pneumonia', 'probability': 0.8, 'positive': True,
                              'model_scores': {'efficientnet_b0': 0.8, 'mobilenet_v2': 0.75, 'torchxrayvision': None},
                              'disagreement': 0.05, 'n_models_used': 2}],
            'heatmaps': {},
            'img_float': __import__('numpy').zeros((224, 224), dtype='float32'),
            'report': {'report_id': 'test', 'generated_at': 'now', 'patient_id': 'anon',
                       'image_filename': 'test.jpg', 'findings': 'f', 'differential': [],
                       'impression': 'i', 'recommendations': ['r'], 'disease_details': [],
                       'disclaimer': 'd', 'llm_generated': False, 'all_predictions': []},
        }


@pytest.fixture
def mocked_model_service(monkeypatch):
    fake = _FakeModelService()
    monkeypatch.setattr('app.main.model_service', fake)
    return fake
