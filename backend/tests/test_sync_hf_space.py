"""
Tests for scripts/sync_hf_space.py path mapping: which repository files go
to the Hugging Face Space clone, and where.
"""
import importlib.util
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location('sync_hf_space', os.path.join(_ROOT, 'scripts', 'sync_hf_space.py'))
sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sync)


def test_backend_app_is_flattened_to_app():
    assert sync.target_path('backend/app/main.py') == 'app/main.py'
    assert sync.target_path('backend/app/routers/predict.py') == 'app/routers/predict.py'


def test_src_keeps_its_place():
    assert sync.target_path('src/models/serving.py') == 'src/models/serving.py'
    assert sync.target_path('src/models/serving_thresholds.json') == 'src/models/serving_thresholds.json'


def test_requirements_move_to_the_space_root():
    assert sync.target_path('backend/requirements.txt') == 'requirements.txt'


def test_everything_else_stays_out_of_the_space():
    for path in ('backend/tests/test_api.py', 'backend/requirements-dev.txt', 'frontend/src/App.tsx',
                 '.env', 'Dockerfile', 'README.md', 'backend/apple.py', 'srcfoo/x.py'):
        assert sync.target_path(path) is None, path
