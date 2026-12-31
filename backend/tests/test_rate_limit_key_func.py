"""
Tests for get_real_client_ip in app/rate_limit.py.

Save this as: backend/tests/test_rate_limit_key_func.py
"""
from starlette.requests import Request
from slowapi.util import get_remote_address

from app.rate_limit import get_real_client_ip


def _make_request(headers=None, client=('testclient', 50000)):
    """Build a bare Starlette Request from a minimal raw ASGI scope dict."""
    raw_headers = []
    if headers:
        for key, value in headers.items():
            raw_headers.append((key.lower().encode('latin-1'), value.encode('latin-1')))
    scope = {
        'type': 'http',
        'method': 'GET',
        'path': '/',
        'headers': raw_headers,
        'client': client,
        'server': ('testserver', 80),
        'query_string': b'',
    }
    return Request(scope)


def test_uses_last_xff_entry_when_present():
    request = _make_request(headers={'X-Forwarded-For': '1.1.1.1, 10.0.0.5'})
    assert get_real_client_ip(request) == '10.0.0.5'


def test_strips_whitespace_around_last_entry():
    request = _make_request(headers={'X-Forwarded-For': '1.1.1.1 , 10.0.0.5 '})
    assert get_real_client_ip(request) == '10.0.0.5'


def test_single_entry_xff_is_used_directly():
    request = _make_request(headers={'X-Forwarded-For': '203.0.113.9'})
    assert get_real_client_ip(request) == '203.0.113.9'


def test_falls_back_to_remote_address_without_xff_header():
    request = _make_request(headers=None)
    assert get_real_client_ip(request) == get_remote_address(request)
