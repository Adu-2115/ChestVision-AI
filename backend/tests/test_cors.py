"""
CORS tightening tests — run with: pytest tests/ -v

Confirms that CORS allow_methods / allow_headers are an explicit list
(GET, POST / Content-Type, Authorization) rather than wildcards, while
the origin allowlist continues to work as before.
"""
from fastapi.testclient import TestClient


def test_preflight_allows_post_with_content_type_from_known_origin():
    from app.main import app
    client = TestClient(app)
    response = client.options(
        '/api/feedback',
        headers={
            'Origin': 'http://localhost:3000',
            'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'content-type',
        },
    )
    assert response.status_code == 200
    assert 'POST' in response.headers.get('access-control-allow-methods', '')
    assert 'content-type' in response.headers.get('access-control-allow-headers', '').lower()
    assert response.headers.get('access-control-allow-origin') == 'http://localhost:3000'


def test_preflight_rejects_unknown_origin():
    from app.main import app
    client = TestClient(app)
    response = client.options(
        '/api/feedback',
        headers={
            'Origin': 'https://evil.example.com',
            'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'content-type',
        },
    )
    assert 'access-control-allow-origin' not in response.headers


def test_preflight_does_not_grant_unlisted_method():
    from app.main import app
    client = TestClient(app)
    response = client.options(
        '/api/feedback',
        headers={
            'Origin': 'http://localhost:3000',
            'Access-Control-Request-Method': 'DELETE',
            'Access-Control-Request-Headers': 'content-type',
        },
    )
    assert 'DELETE' not in response.headers.get('access-control-allow-methods', '')


def test_preflight_allows_authorization_header():
    from app.main import app
    client = TestClient(app)
    response = client.options(
        '/api/feedback',
        headers={
            'Origin': 'http://localhost:3000',
            'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'authorization',
        },
    )
    assert 'authorization' in response.headers.get('access-control-allow-headers', '').lower()


def test_actual_get_request_still_gets_cors_header():
    from app.main import app
    client = TestClient(app)
    response = client.get('/health', headers={'Origin': 'http://localhost:3000'})
    assert response.headers.get('access-control-allow-origin') == 'http://localhost:3000'
