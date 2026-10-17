"""
Tests for GET /api/scans/{scan_id}/report.pdf — the server-side PDF
report route that replaces the old, vulnerable POST /api/report/generate
(which rendered raw client-supplied JSON) and the dead GET
/api/report/{scan_id} stub.

Run with: pytest tests/test_report_from_scan.py -v
"""
from fastapi.testclient import TestClient

from app import report_token


FIXTURE_SCAN = {
    'scan_id': 42,
    'predictions': [
        {'disease': 'Pneumonia', 'probability': 0.8, 'positive': True},
    ],
    'report': {
        'report_id': 'rpt-42',
        'generated_at': '2026-10-17T00:00:00Z',
        'patient_id': 'anon',
        'image_filename': 'xray.png',
        'all_predictions': [
            {'disease': 'Pneumonia', 'probability': 0.8},
        ],
        'findings': 'f',
        'impression': 'i',
        'recommendations': ['r'],
        'disease_details': [],
        'disclaimer': 'd',
    },
}


def _client():
    from app.main import app
    return TestClient(app)


def test_report_download_200_builds_pdf_from_stored_report(monkeypatch):
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: FIXTURE_SCAN)

    client = _client()
    token = report_token.generate_token(FIXTURE_SCAN['scan_id'])
    response = client.get(f"/api/scans/{FIXTURE_SCAN['scan_id']}/report.pdf?token={token}")

    assert response.status_code == 200
    assert response.headers['content-type'].startswith('application/pdf')


def test_report_download_404_on_invalid_token(monkeypatch):
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: FIXTURE_SCAN)

    client = _client()
    response = client.get(f"/api/scans/{FIXTURE_SCAN['scan_id']}/report.pdf?token=garbage-not-a-real-token")

    assert response.status_code == 404


def test_report_download_404_on_unknown_scan(monkeypatch):
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: None)

    client = _client()
    some_id = 999
    token = report_token.generate_token(some_id)
    response = client.get(f"/api/scans/{some_id}/report.pdf?token={token}")

    assert response.status_code == 404


def test_report_download_404_bodies_are_identical_for_both_cases(monkeypatch):
    client = _client()

    # Case 1: scan exists, token is wrong.
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: FIXTURE_SCAN)
    response_bad_token = client.get(
        f"/api/scans/{FIXTURE_SCAN['scan_id']}/report.pdf?token=garbage-not-a-real-token"
    )

    # Case 2: token is valid-looking, scan doesn't exist.
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: None)
    some_id = 999
    token = report_token.generate_token(some_id)
    response_unknown_scan = client.get(f"/api/scans/{some_id}/report.pdf?token={token}")

    assert response_bad_token.status_code == response_unknown_scan.status_code == 404
    assert response_bad_token.json() == response_unknown_scan.json()
    assert response_bad_token.content == response_unknown_scan.content


def test_report_download_does_not_write_to_reports_dir(monkeypatch):
    import os
    from app.config import REPORTS_DIR

    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: FIXTURE_SCAN)
    expected_path = os.path.join(REPORTS_DIR, f"{FIXTURE_SCAN['scan_id']}.pdf")
    if os.path.exists(expected_path):
        os.remove(expected_path)

    client = _client()
    token = report_token.generate_token(FIXTURE_SCAN['scan_id'])
    response = client.get(f"/api/scans/{FIXTURE_SCAN['scan_id']}/report.pdf?token={token}")

    assert response.status_code == 200
    assert not os.path.exists(expected_path)


def test_report_download_sets_attachment_filename(monkeypatch):
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: FIXTURE_SCAN)

    client = _client()
    token = report_token.generate_token(FIXTURE_SCAN['scan_id'])
    response = client.get(f"/api/scans/{FIXTURE_SCAN['scan_id']}/report.pdf?token={token}")

    disposition = response.headers.get('content-disposition', '')
    assert 'attachment' in disposition
    assert f"ChestVision_Report_{FIXTURE_SCAN['scan_id']}.pdf" in disposition


def test_report_download_500_detail_does_not_leak_exception_text(monkeypatch):
    monkeypatch.setattr('app.db.get_scan_by_id', lambda sid: FIXTURE_SCAN)

    def _boom(*args, **kwargs):
        raise RuntimeError("SUPER_SECRET_INTERNAL_DETAIL")

    monkeypatch.setattr('app.routers.report.generate_pdf', _boom)

    client = _client()
    token = report_token.generate_token(FIXTURE_SCAN['scan_id'])
    response = client.get(f"/api/scans/{FIXTURE_SCAN['scan_id']}/report.pdf?token={token}")

    assert response.status_code == 500
    assert 'SUPER_SECRET_INTERNAL_DETAIL' not in response.text


def test_generate_pdf_escapes_special_characters_in_report_text():
    from app.routers.report import generate_pdf

    malicious_report = dict(FIXTURE_SCAN['report'])
    malicious_report['findings'] = 'Possible <injected>&lt;tag&gt; & "quotes" <b>bold-attempt</b>'
    malicious_report['impression'] = '<unclosed-tag'
    malicious_report['recommendations'] = ['<script>alert(1)</script>']
    malicious_report['disease_details'] = [
        {'disease': '<b>Fake</b>', 'description': 'desc & more', 'specialist': '<i>Dr. X</i>'}
    ]
    malicious_report['disclaimer'] = 'Disclaimer with <unterminated & raw'

    pdf_bytes = generate_pdf(malicious_report)

    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes[:4] == b'%PDF'


def _make_fake_xray_bytes(size=200) -> bytes:
    import io
    import numpy as np
    from PIL import Image

    arr = np.random.randint(40, 220, size=(size, size), dtype=np.uint8)
    arr[0:size // 3, :] = np.random.randint(0, 60, size=(size // 3, size))
    arr[2 * size // 3:, :] = np.random.randint(190, 255, size=(size - 2 * size // 3, size))
    img = Image.fromarray(arr, mode='L').convert('RGB')
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def test_predict_cache_hit_report_token_is_none_in_production_without_secret(monkeypatch):
    import io

    monkeypatch.delenv('REPORT_TOKEN_SECRET', raising=False)
    monkeypatch.setenv('ENVIRONMENT', 'production')
    monkeypatch.setattr(
        'app.db.find_cached_scan',
        lambda *a, **kw: {'scan_id': 42, 'predictions': [], 'report': {}},
    )

    client = _client()
    image_bytes = _make_fake_xray_bytes()
    response = client.post(
        '/api/predict',
        files={'file': ('xray.png', io.BytesIO(image_bytes), 'image/png')},
        data={'age': '60', 'sex': 'Unknown'},
        headers={'X-Forwarded-For': '10.200.0.2'},
    )

    assert response.status_code == 200
    body = response.json()
    assert body['from_cache'] is True
    assert body['report_token'] is None


def test_predict_fresh_inference_report_token_is_none_in_production_without_secret(
    monkeypatch, mocked_model_service
):
    import io

    monkeypatch.delenv('REPORT_TOKEN_SECRET', raising=False)
    monkeypatch.setenv('ENVIRONMENT', 'production')
    # No cache hit, so the fresh-inference branch runs.
    monkeypatch.setattr('app.db.find_cached_scan', lambda *a, **kw: None)
    monkeypatch.setattr('app.db.save_scan', lambda *a, **kw: 43)

    fake = mocked_model_service
    fake.release_event.set()

    client = _client()
    image_bytes = _make_fake_xray_bytes()
    response = client.post(
        '/api/predict',
        files={'file': ('xray.png', io.BytesIO(image_bytes), 'image/png')},
        data={'age': '60', 'sex': 'Unknown'},
        headers={'X-Forwarded-For': '10.200.0.3'},
    )

    assert response.status_code == 200
    body = response.json()
    assert body['scan_db_id'] == 43
    assert body['report_token'] is None


def test_old_report_generate_route_is_gone():
    client = _client()
    response = client.post('/api/report/generate', json={'anything': 'here'})
    assert response.status_code in (404, 405)


def test_old_report_stub_route_is_gone():
    client = _client()
    response = client.get('/api/report/some-id')
    assert response.status_code in (404, 405)


def test_predict_response_includes_report_token(mocked_model_service):
    import io
    import numpy as np
    from PIL import Image
    from app import report_token as rt

    def make_fake_xray_bytes(size=200) -> bytes:
        arr = np.random.randint(40, 220, size=(size, size), dtype=np.uint8)
        arr[0:size // 3, :] = np.random.randint(0, 60, size=(size // 3, size))
        arr[2 * size // 3:, :] = np.random.randint(190, 255, size=(size - 2 * size // 3, size))
        img = Image.fromarray(arr, mode='L').convert('RGB')
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return buf.getvalue()

    fake = mocked_model_service
    fake.release_event.set()

    client = _client()
    image_bytes = make_fake_xray_bytes()
    response = client.post(
        '/api/predict',
        files={'file': ('xray.png', io.BytesIO(image_bytes), 'image/png')},
        data={'age': '60', 'sex': 'Unknown'},
        headers={'X-Forwarded-For': '10.200.0.1'},
    )

    assert response.status_code == 200
    body = response.json()
    assert 'scan_db_id' in body
    assert 'report_token' in body

    if body['scan_db_id'] is not None:
        assert rt.verify_token(body['scan_db_id'], body['report_token']) is True
    else:
        assert body['report_token'] is None
