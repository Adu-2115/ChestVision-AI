import os

# ── Paths — work locally (Windows) and in Docker (Linux) ─
BASE_DIR              = os.getenv('BASE_DIR',        '/app')

# ── Model version tag ─────────────────────────────────────
# Names the checkpoints being served. It is part of the dedup cache key, so
# changing it stops old cached predictions being returned for a new model.
# For the final models it must equal the `serving_version` inside the serving
# checkpoints and src/models/serving_thresholds.json (written together by
# src/export_serving.py); startup fails if they differ.
MODEL_VERSION = os.getenv('MODEL_VERSION', 'final-v1-2026-10-19')

# Serving checkpoints live in checkpoints_serving/<MODEL_VERSION>/ with the
# version in the filename, so a new version never overwrites the previous one.
# To roll back to the legacy checkpoints set CHECKPOINT_PATH,
# MOBILENET_CHECKPOINT_PATH and MODEL_VERSION explicitly.
def _serving_checkpoint(base_dir: str, model_key: str) -> str:
    return os.path.join(base_dir, 'checkpoints_serving', MODEL_VERSION,
                        f'{model_key}_{MODEL_VERSION}.pth')

CHECKPOINT            = os.getenv('CHECKPOINT_PATH', _serving_checkpoint(BASE_DIR, 'efficientnet_b0'))
MOBILENET_CHECKPOINT  = os.getenv('MOBILENET_CHECKPOINT_PATH', _serving_checkpoint(BASE_DIR, 'mobilenet_v2'))
UPLOAD_DIR            = os.getenv('UPLOAD_DIR',      os.path.join(BASE_DIR, 'uploads'))
REPORTS_DIR           = os.getenv('REPORTS_DIR',     os.path.join(BASE_DIR, 'reports'))
FRONTEND_URL          = os.getenv('FRONTEND_URL',    'http://localhost:3000')

# ── Database (Supabase Postgres) ──────────────────────────
DATABASE_URL = os.getenv('DATABASE_URL')

# ── Local Windows override (dev only) ────────────────────
if os.name == 'nt':  # Windows
    _win_base            = r'D:\Projects\ChestVision-AI'
    CHECKPOINT           = os.getenv('CHECKPOINT_PATH', _serving_checkpoint(_win_base, 'efficientnet_b0'))
    MOBILENET_CHECKPOINT = os.getenv('MOBILENET_CHECKPOINT_PATH', _serving_checkpoint(_win_base, 'mobilenet_v2'))
    UPLOAD_DIR           = os.getenv('UPLOAD_DIR',
                              os.path.join(_win_base, 'backend', 'uploads'))
    REPORTS_DIR          = os.getenv('REPORTS_DIR',
                              os.path.join(_win_base, 'backend', 'reports'))