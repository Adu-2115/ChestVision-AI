"""
Tests for the concurrency gating added to /api/predict: the bounded
ConcurrencyGate around model_service.run_inference(...), and the move of
every other blocking call (file write, image decode, OOD check, cache
lookup, DB save, image encoding, cleanup) off the event loop and into the
general_executor threadpool.

Run with: pytest tests/test_predict_concurrency.py -v

Note: app.main's lifespan doesn't run under TestClient without an explicit
context manager (see test_api.py), so model_service/ood_checker stay None
unless patched — the mocked_model_service fixture (conftest.py) patches
app.main.model_service, and ood_checker is left None so the OOD-check
branch in predict.py is skipped entirely, giving a clean path straight to
the gated inference call.
"""
import io
import time
import concurrent.futures

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient


def make_fake_xray_bytes(size=200) -> bytes:
    """
    Builds a synthetic grayscale image with X-ray-like statistical
    properties (per is_valid_xray's thresholds: std_dev >= 25, dark_ratio
    >= 0.05, bright_ratio >= 0.03, non_zero_bins >= 10, color_diff <= 20,
    100 <= h,w <= 10000), encoded as real PNG bytes.
    """
    arr = np.random.randint(40, 220, size=(size, size), dtype=np.uint8)
    arr[0:size // 3, :] = np.random.randint(0, 60, size=(size // 3, size))
    arr[2 * size // 3:, :] = np.random.randint(190, 255, size=(size - 2 * size // 3, size))
    img = Image.fromarray(arr, mode='L').convert('RGB')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


_next_fake_ip = [1]


def _unique_client_ip() -> str:
    """
    predict.py's @limiter.limit("5/minute") is keyed by client IP
    (app.rate_limit.get_real_client_ip), which falls back to
    request.client.host — TestClient's default ('testclient') is shared
    by every request in the whole pytest session unless overridden. Using
    a distinct X-Forwarded-For per request here keeps these concurrency
    tests independent of that per-IP cap (and of any quota other test
    files may have already consumed under the shared default key).
    """
    _next_fake_ip[0] += 1
    return f"10.123.0.{_next_fake_ip[0] % 254 + 1}"


def _post_predict(client: TestClient, image_bytes: bytes, client_ip: str = None):
    client_ip = client_ip or _unique_client_ip()
    return client.post(
        '/api/predict',
        files={'file': ('xray.png', io.BytesIO(image_bytes), 'image/png')},
        data={'age': '60', 'sex': 'Unknown'},
        headers={'X-Forwarded-For': client_ip},
    )


def test_predict_succeeds_under_the_cap(mocked_model_service):
    from app.main import app
    client = TestClient(app)

    fake = mocked_model_service
    fake.release_event.set()  # run_inference returns immediately

    image_bytes = make_fake_xray_bytes()
    response = _post_predict(client, image_bytes)

    assert response.status_code == 200
    body = response.json()
    assert 'scan_db_id' in body
    assert body['from_cache'] is False
    assert body['predictions'][0]['disease'] == 'Pneumonia'


def test_predict_returns_429_when_concurrency_cap_exceeded(monkeypatch, mocked_model_service):
    from app.main import app
    from app.concurrency import inference_gate

    monkeypatch.setattr(inference_gate, 'limit', 1)

    client = TestClient(app)
    fake = mocked_model_service
    # release_event intentionally left unset — request 1 will block inside
    # run_inference until the test explicitly releases it.

    image_bytes_1 = make_fake_xray_bytes()
    image_bytes_2 = make_fake_xray_bytes()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future_1 = pool.submit(_post_predict, client, image_bytes_1)

        # Wait until request 1 has genuinely acquired the gate and is
        # inside run_inference before firing request 2.
        started = fake.started_event.wait(timeout=5)
        assert started, "request 1 never reached run_inference"

        future_2 = pool.submit(_post_predict, client, image_bytes_2)
        response_2 = future_2.result(timeout=10)

        assert response_2.status_code == 429
        retry_after = response_2.headers.get('Retry-After')
        assert retry_after is not None
        assert int(retry_after) > 0

        # Let request 1 finish and free the slot.
        fake.release_event.set()
        response_1 = future_1.result(timeout=10)
        assert response_1.status_code == 200


def test_predict_retry_after_header_is_numeric_and_positive(monkeypatch, mocked_model_service):
    from app.main import app
    from app.concurrency import inference_gate

    monkeypatch.setattr(inference_gate, 'limit', 1)

    client = TestClient(app)
    fake = mocked_model_service

    image_bytes_1 = make_fake_xray_bytes()
    image_bytes_2 = make_fake_xray_bytes()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future_1 = pool.submit(_post_predict, client, image_bytes_1)

        started = fake.started_event.wait(timeout=5)
        assert started, "request 1 never reached run_inference"

        future_2 = pool.submit(_post_predict, client, image_bytes_2)
        response_2 = future_2.result(timeout=10)

        assert response_2.status_code == 429
        retry_after = int(response_2.headers['Retry-After'])
        assert retry_after > 0

        fake.release_event.set()
        future_1.result(timeout=10)


def test_predict_gate_releases_even_when_inference_raises(mocked_model_service):
    from app.main import app
    client = TestClient(app)

    fake = mocked_model_service
    fake.should_raise = True
    fake.release_event.set()

    image_bytes_1 = make_fake_xray_bytes()
    response_1 = _post_predict(client, image_bytes_1)
    assert response_1.status_code == 500

    # Reset the fake for a second, successful request — if the gate's
    # slot wasn't released on the exception path, this would come back
    # 429 instead of a normal result.
    fake.should_raise = False
    fake.started_event.clear()
    fake.release_event.set()

    image_bytes_2 = make_fake_xray_bytes()
    response_2 = _post_predict(client, image_bytes_2)
    assert response_2.status_code != 429
    assert response_2.status_code == 200
