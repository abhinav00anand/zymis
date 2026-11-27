"""Tests for API authentication, CORS allowlists, and endpoint security."""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

# Guard against broken ujson DLL on Windows Python 3.14
if "ujson" not in sys.modules:
    try:
        import ujson  # noqa: F401
    except ImportError:
        sys.modules["ujson"] = None  # type: ignore[assignment]

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from starlette.testclient import TestClient

from apps.api.main import app, resolve_cors_configuration, verify_token


@pytest.fixture(autouse=True)
def clean_env():
    """Ensure clean environment before and after each test."""
    old_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(old_env)


def test_verify_token_missing():
    """Test verify_token raises 401 when no credentials are provided."""
    os.environ["ZYMIS_API_KEY"] = "secret_key_123"
    with pytest.raises(HTTPException) as exc_info:
        verify_token(None)
    assert exc_info.value.status_code == 401
    assert "Missing Bearer authentication token" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_invalid():
    """Test verify_token raises 401 when wrong bearer token is provided."""
    os.environ["ZYMIS_API_KEY"] = "secret_key_123"
    cred = HTTPAuthorizationCredentials(scheme="Bearer", credentials="wrong_password")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(cred)
    assert exc_info.value.status_code == 401
    assert "Invalid or expired API token" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_valid():
    """Test verify_token returns token string when bearer matches ZYMIS_API_KEY."""
    os.environ["ZYMIS_API_KEY"] = "secret_key_123"
    cred = HTTPAuthorizationCredentials(scheme="Bearer", credentials="secret_key_123")
    res = verify_token(cred)
    assert res == "secret_key_123"


def test_verify_token_whitespace_treated_as_missing():
    """Verify that whitespace-only bearer credentials raise 401 Unauthorized."""
    os.environ["ZYMIS_API_KEY"] = "valid_key_123"
    cred = HTTPAuthorizationCredentials(scheme="Bearer", credentials="   ")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(cred)
    assert exc_info.value.status_code == 401
    assert "Missing Bearer authentication token" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_server_unconfigured():
    """Test verify_token raises 401 if server has no ZYMIS_API_KEY configured."""
    os.environ.pop("ZYMIS_API_KEY", None)
    cred = HTTPAuthorizationCredentials(scheme="Bearer", credentials="any")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(cred)
    assert exc_info.value.status_code == 401
    assert "not configured on server" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_rejects_cloud_keys_when_zymis_api_key_unset(monkeypatch):
    """When ZYMIS_API_KEY is unset, presenting cloud provider keys must return 401, not authenticate."""
    monkeypatch.delenv("ZYMIS_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-mock-key-12345")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-mock-key-12345")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaSyD-mock-key-12345")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-mock-key-12345")
    monkeypatch.setenv("ZEPHYR_API_KEY", "zph_tmp_mock-key-12345")

    cred = HTTPAuthorizationCredentials(scheme="Bearer", credentials="sk-proj-mock-key-12345")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(cred)
    assert exc_info.value.status_code == 401
    assert "ZYMIS_API_KEY is not configured on server" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_rejects_cloud_keys_when_zymis_api_key_set(monkeypatch):
    """When ZYMIS_API_KEY is set, presenting cloud provider keys must be rejected."""
    monkeypatch.setenv("ZYMIS_API_KEY", "valid_zymis_token")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-mock-key-12345")
    cred = HTTPAuthorizationCredentials(scheme="Bearer", credentials="sk-proj-mock-key-12345")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(cred)
    assert exc_info.value.status_code == 401
    assert "Invalid or expired API token" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_rejects_dev_mode_bypass(monkeypatch):
    """Local mode and deferred init flags must NOT bypass API authentication."""
    monkeypatch.delenv("ZYMIS_API_KEY", raising=False)
    monkeypatch.setenv("ZYMIS_LOCAL_MODE", "1")
    monkeypatch.setenv("ZYMIS_DEFERRED_INIT", "1")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(None)
    assert exc_info.value.status_code == 401
    assert "ZYMIS_API_KEY is not configured on server" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_verify_token_rejects_anonymous_bypass(monkeypatch):
    """ZYMIS_ALLOW_ANONYMOUS must NOT allow unauthenticated access when strict auth is enforced."""
    monkeypatch.delenv("ZYMIS_API_KEY", raising=False)
    monkeypatch.setenv("ZYMIS_ALLOW_ANONYMOUS", "1")
    with pytest.raises(HTTPException) as exc_info:
        verify_token(None)
    assert exc_info.value.status_code == 401
    assert "ZYMIS_API_KEY is not configured on server" in exc_info.value.detail
    assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"


def test_health_endpoint_public():
    """Test /health endpoint is publicly accessible without auth token."""
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_protected_audit_endpoint_rejects_unauthenticated():
    """Test /audit endpoint rejects request missing Authorization header."""
    os.environ["ZYMIS_API_KEY"] = "test_key_999"
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/audit")
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_protected_audit_endpoint_rejects_invalid_token():
    """Test /audit endpoint rejects request with invalid bearer token."""
    os.environ["ZYMIS_API_KEY"] = "test_key_999"
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/audit", headers={"Authorization": "Bearer bad_token"})
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_protected_audit_endpoint_accepts_valid_token():
    """Test /audit endpoint accepts valid token and queries audit ledger."""
    os.environ["ZYMIS_API_KEY"] = "test_key_999"
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/audit", headers={"Authorization": "Bearer test_key_999"})
    assert resp.status_code == 200
    assert isinstance(resp.json(), list)


@pytest.mark.parametrize(
    "header_value",
    [
        "",
        "Bearer",
        "Bearer ",
        "Bearer   ",
        "Basic dXNlcjpwYXNz",
        "Token some_token",
        "Bearer token extra_arg",
    ],
)
def test_verify_token_malformed_headers(header_value):
    """Malformed Authorization headers must be rejected with 401."""
    os.environ["ZYMIS_API_KEY"] = "secret_123"
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/audit", headers={"Authorization": header_value})
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/tasks"),
        ("GET", "/tasks"),
        ("GET", "/tasks/test-task-1"),
        ("POST", "/tasks/test-task-1/cancel"),
        ("POST", "/tasks/test-task-1/force-merge"),
        ("POST", "/tasks/test-task-1/retry"),
        ("GET", "/metrics/summary"),
        ("GET", "/cost/status"),
        ("GET", "/providers"),
        ("GET", "/rag/status"),
        ("POST", "/direct-model/run"),
        ("GET", "/audit"),
    ],
)
def test_all_protected_endpoints_reject_unauthenticated(method, path):
    """All 12 protected endpoints must return 401 when requested without Authorization header."""
    os.environ["ZYMIS_API_KEY"] = "secret_123"
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.request(method, path)
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


def test_cors_preflight_allowed_origin():
    """Test preflight OPTIONS request from whitelisted origin receives CORS headers."""
    client = TestClient(app, raise_server_exceptions=False)
    headers = {
        "Origin": "http://localhost:3000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Authorization,Content-Type",
    }
    resp = client.options("/tasks", headers=headers)
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert resp.headers.get("access-control-allow-credentials") == "true"


def test_cors_preflight_disallowed_origin():
    """Test preflight request from unauthorized origin does not receive allow-origin."""
    client = TestClient(app, raise_server_exceptions=False)
    headers = {
        "Origin": "http://malicious-site.example.com",
        "Access-Control-Request-Method": "POST",
    }
    resp = client.options("/tasks", headers=headers)
    assert "access-control-allow-origin" not in resp.headers


def test_cors_simple_request_from_allowed_origin():
    """Simple GET request from allowed origin must receive CORS allow headers."""
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert resp.headers.get("access-control-allow-credentials") == "true"


def test_cors_simple_request_from_forbidden_origin():
    """Simple request from disallowed origin must NOT receive allow-origin header."""
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.get("/health", headers={"Origin": "http://evil.attacker.com"})
    assert "access-control-allow-origin" not in resp.headers


def test_resolve_cors_configuration_wildcard_disables_credentials():
    """Verify that wildcard origin '*' forces allow_credentials to False."""
    with patch.dict(os.environ, {"ZYMIS_CORS_ORIGINS": "*"}):
        origins, allow_creds = resolve_cors_configuration()
        assert origins == ["*"]
        assert allow_creds is False


def test_resolve_cors_configuration_custom_origins():
    """Verify that custom comma-separated origins enable credentials without wildcards."""
    with patch.dict(
        os.environ, {"ZYMIS_CORS_ORIGINS": "https://dashboard.zymis.ai, https://app.zymis.ai"}
    ):
        origins, allow_creds = resolve_cors_configuration()
        assert origins == ["https://dashboard.zymis.ai", "https://app.zymis.ai"]
        assert allow_creds is True


def test_resolve_cors_configuration_defaults():
    """Verify default CORS origins and credentials configuration."""
    with patch.dict(os.environ, {}, clear=True):
        origins, allow_creds = resolve_cors_configuration()
        assert "http://localhost:3000" in origins
        assert "http://127.0.0.1:8000" in origins
        assert allow_creds is True
