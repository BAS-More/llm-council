"""Runtime test of the auth middleware, /healthz and /internal/auth-counters with the
real starlette app (skipped when the server deps are not installed).

Proves a token rotation needs NO restart: the token file is replaced atomically
while the same app instance keeps serving, and both slots work during dual-accept.
"""
import importlib.util
import os
import sys

import pytest

pytest.importorskip("mcp")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture
def client(tmp_path, monkeypatch):
    f = tmp_path / "tokens"
    f.write_text("current=old-token-000000000000\n", encoding="utf-8")
    monkeypatch.setenv("COUNCIL_MCP_TOKEN_FILE", str(f))
    monkeypatch.setenv("COUNCIL_MCP_TOKEN", "")
    spec = importlib.util.spec_from_file_location("_council_rt", os.path.join(HERE, "council_mcp_server.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with TestClient(m.app, base_url="http://127.0.0.1:8002") as c:
        yield c, f


def _swap(f, text):
    tmp = f.parent / ".tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, f)


def _login(c, token):
    return c.get("/internal/auth-counters", headers={"Authorization": f"Bearer {token}"})


def test_rotation_without_restart(client):
    c, f = client
    h = c.get("/healthz").json()
    assert h["tokens"] == 1 and h["token_source"] == "file"
    assert _login(c, "old-token-000000000000").status_code == 200
    _swap(f, "current=new-token-000000000000\nprevious=old-token-000000000000\n")
    assert _login(c, "new-token-000000000000").status_code == 200
    assert _login(c, "old-token-000000000000").status_code == 200       # dual-accept
    assert c.get("/healthz").json()["tokens"] == 2
    _swap(f, "current=new-token-000000000000\n")
    assert _login(c, "old-token-000000000000").status_code == 401       # retired
    assert _login(c, "new-token-000000000000").status_code == 200


def test_counters_count_mcp_logins_per_slot_but_not_their_own_polls(client):
    c, f = client
    _swap(f, "current=new-token-000000000000\nprevious=old-token-000000000000\n")
    for tok in ("new-token-000000000000", "old-token-000000000000", "new-token-000000000000"):
        c.post("/mcp", headers={"Authorization": f"Bearer {tok}"}, json={})
    counts = _login(c, "new-token-000000000000").json()
    assert counts == {"current": 2, "previous": 1}
    assert _login(c, "new-token-000000000000").json() == counts        # polling adds nothing


def test_counters_require_a_valid_token(client):
    c, _ = client
    assert c.get("/internal/auth-counters").status_code == 401
    assert _login(c, "wrong").status_code == 401


def test_healthz_never_reveals_a_token(client):
    c, _ = client
    body = c.get("/healthz").text
    assert "old-token" not in body
