"""
Tests for app/report_token.py — pure HMAC logic, no FastAPI/DB involved.

Run with: pytest tests/test_report_token.py -v
"""
import pytest

from app import report_token


def test_token_roundtrip_verifies():
    token = report_token.generate_token(5)
    assert report_token.verify_token(5, token) is True


def test_token_rejects_wrong_scan_id():
    token = report_token.generate_token(5)
    assert report_token.verify_token(6, token) is False


def test_token_rejects_tampered_token():
    token = report_token.generate_token(5)
    # Flip one character (keep length the same, just change the value).
    flipped_char = '0' if token[0] != '0' else '1'
    tampered = flipped_char + token[1:]
    assert report_token.verify_token(5, tampered) is False


def test_token_rejects_empty_or_missing():
    assert report_token.verify_token(5, "") is False
    assert report_token.verify_token(5, None) is False


def test_is_configured_true_with_explicit_secret(monkeypatch):
    monkeypatch.setenv('REPORT_TOKEN_SECRET', 'a-real-secret')
    assert report_token.is_configured() is True


def test_is_configured_true_in_development_without_secret(monkeypatch):
    monkeypatch.delenv('REPORT_TOKEN_SECRET', raising=False)
    monkeypatch.setenv('ENVIRONMENT', 'development')
    assert report_token.is_configured() is True


def test_is_configured_false_in_production_without_secret(monkeypatch):
    monkeypatch.delenv('REPORT_TOKEN_SECRET', raising=False)
    monkeypatch.setenv('ENVIRONMENT', 'production')
    assert report_token.is_configured() is False


def test_generate_token_raises_in_production_without_secret(monkeypatch):
    monkeypatch.delenv('REPORT_TOKEN_SECRET', raising=False)
    monkeypatch.setenv('ENVIRONMENT', 'production')
    with pytest.raises(RuntimeError):
        report_token.generate_token(5)


def test_verify_token_returns_false_in_production_without_secret(monkeypatch):
    monkeypatch.delenv('REPORT_TOKEN_SECRET', raising=False)
    monkeypatch.setenv('ENVIRONMENT', 'production')
    assert report_token.verify_token(5, 'anything') is False


def test_generate_token_works_in_production_with_explicit_secret(monkeypatch):
    monkeypatch.setenv('ENVIRONMENT', 'production')
    monkeypatch.setenv('REPORT_TOKEN_SECRET', 'a-real-secret')
    token = report_token.generate_token(5)
    assert report_token.verify_token(5, token) is True
