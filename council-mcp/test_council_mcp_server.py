#!/usr/bin/env python3
"""Tests for scripts/council-mcp/council_mcp_server.py — pure logic (no server deps).

Covers the Cloudflare-safety + auth + result-shaping logic the MCP tools rely on:
clamp_wait, check_bearer (fail-closed), build_start_payload, shape_result, poll_until.
The httpx/mcp/starlette runtime wiring is import-guarded, so this runs without them.

Run: python tests/test_council_mcp_server.py   (or python -m pytest tests/)
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(rel):
    spec = importlib.util.spec_from_file_location("_council_mcp_uut", os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# The server lives at council-mcp/ (the old scripts/council-mcp/ path no longer exists).
mod = _load("council-mcp/council_mcp_server.py")


def test_clamp_wait_caps_below_cloudflare():
    assert mod.clamp_wait(1000) == 90          # never exceeds the ~100s edge ceiling
    assert mod.clamp_wait(45) == 45
    assert mod.clamp_wait(-5) == 0
    assert mod.clamp_wait("not a number") == 90


def test_check_bearer_fail_closed_without_token():
    ok, reason = mod.check_bearer("Bearer anything", "")
    assert ok is False and "fail-closed" in reason


def test_check_bearer_missing_header():
    assert mod.check_bearer(None, "secret")[0] is False


def test_check_bearer_malformed():
    assert mod.check_bearer("secret", "secret")[0] is False        # no 'Bearer ' scheme
    assert mod.check_bearer("Basic Zm9v", "secret")[0] is False


def test_check_bearer_wrong_and_right_token():
    assert mod.check_bearer("Bearer nope", "secret")[0] is False
    assert mod.check_bearer("Bearer secret", "secret")[0] is True
    assert mod.check_bearer("bearer secret", "secret")[0] is True  # scheme case-insensitive


def test_build_start_payload():
    assert mod.build_start_payload("Q") == {"prompt": "Q"}
    p = mod.build_start_payload("Q", {"risk-manager": {"beta": 0.0}})
    assert p["roles"] == {"risk-manager": {"beta": 0.0}}


def test_shape_result_pending_and_error():
    assert mod.shape_result("pending", {})["status"] == "pending"
    err = mod.shape_result("error", {"error": "boom"})
    assert err["status"] == "error" and err["error"] == "boom"


def test_shape_result_done_extracts_synthesis():
    body = {"stage1": [{"model": "a"}, {"model": "b"}],
            "stage3": {"response": "Chairman synthesis."},
            "metadata": {"chairman": "anthropic/claude-opus-4-8"}}
    out = mod.shape_result("done", body)
    assert out["status"] == "done"
    assert out["synthesis"] == "Chairman synthesis."
    assert out["chairman"] == "anthropic/claude-opus-4-8"
    assert out["roles_responded"] == 2


def test_poll_until_returns_when_done():
    seq = [("pending", {}), ("pending", {}),
           ("done", {"stage3": {"response": "ok"}, "stage1": [{"m": 1}], "metadata": {}})]
    calls = {"n": 0, "slept": 0}

    def getter(_jid):
        i = min(calls["n"], len(seq) - 1)
        calls["n"] += 1
        return seq[i]

    def sleeper(_s):
        calls["slept"] += 1

    out = mod.poll_until("job", wait=90, getter=getter, sleeper=sleeper, interval=3)
    assert out["status"] == "done" and out["synthesis"] == "ok"
    assert calls["slept"] >= 1                  # it polled at least once


def test_poll_until_times_out_pending():
    out = mod.poll_until("job", wait=6, getter=lambda _j: ("pending", {}),
                         sleeper=lambda _s: None, interval=3)
    assert out["status"] == "pending"


# --- token file, two slots, counters (rotation without restart) ---------------

def test_parse_token_file():
    assert mod.parse_token_file("current=a1\nprevious=b2\n# x\njunk") == {"current": "a1", "previous": "b2"}
    assert mod.parse_token_file("") == {}


def test_slots_accept_current_and_previous_only():
    slots = {"current": "new-token", "previous": "old-token"}
    assert mod.check_bearer_slots("Bearer new-token", slots)[2] == "current"
    assert mod.check_bearer_slots("Bearer old-token", slots)[2] == "previous"
    assert mod.check_bearer_slots("Bearer other", slots)[0] is False
    assert mod.check_bearer_slots("Bearer new-token", {})[0] is False          # fail-closed
    assert mod.check_bearer_slots("Bearer old-token", {"current": "new-token"})[0] is False


def test_token_store_prefers_file_and_reloads_without_restart(tmp_path):
    f = tmp_path / "tokens"
    store = mod.TokenStore(str(f), "env-token")
    assert store.slots() == {"current": "env-token"} and store.source() == "env"  # no file yet
    f.write_text("current=file-old\n", encoding="utf-8")
    assert store.slots() == {"current": "file-old"} and store.source() == "file"
    tmp = tmp_path / ".tmp"
    tmp.write_text("current=file-new\nprevious=file-old\n", encoding="utf-8")
    os.replace(tmp, f)                                     # atomic replace, as the vault does
    assert store.slots() == {"current": "file-new", "previous": "file-old"}
    tmp.write_text("current=file-new\n", encoding="utf-8")
    os.replace(tmp, f)
    assert store.slots() == {"current": "file-new"}


def test_env_is_a_first_install_fallback_only(tmp_path):
    f = tmp_path / "tokens"
    f.write_text("previous=only-old\n", encoding="utf-8")
    assert mod.TokenStore(str(f), "env-token").slots() == {"current": "env-token"}  # never loaded
    assert mod.TokenStore(str(f), "").slots() == {}                          # both empty: deny


def test_file_mode_is_sticky_and_fails_closed(tmp_path):
    # After a rotation the env token is a RETIRED one: losing the file must deny,
    # never bring the old token back (P3 review F1).
    f = tmp_path / "tokens"
    f.write_text("current=rotated-token\n", encoding="utf-8")
    store = mod.TokenStore(str(f), "retired-env-token")
    assert store.slots() == {"current": "rotated-token"}
    os.remove(f)
    assert store.slots() == {} and store.source() == "none"
    f.write_text("\n", encoding="utf-8")
    assert store.slots() == {}
    f.write_text("current=rotated-token\n", encoding="utf-8")
    assert store.slots() == {"current": "rotated-token"}


def test_transient_read_error_keeps_last_good_and_retries(tmp_path, monkeypatch):
    f = tmp_path / "tokens"
    f.write_text("current=t1\n", encoding="utf-8")
    store = mod.TokenStore(str(f), "env-token")
    assert store.slots() == {"current": "t1"}
    tmp = tmp_path / ".tmp"
    tmp.write_text("current=t2\nprevious=t1\n", encoding="utf-8")
    os.replace(tmp, f)
    real_open = open
    fails = {"n": 1}

    def flaky_open(path, *a, **k):
        if str(path) == str(f) and fails["n"]:
            fails["n"] -= 1
            raise OSError(24, "Too many open files")
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", flaky_open)
    assert store.slots() == {"current": "t1"}                 # last good, not env
    assert store.slots() == {"current": "t2", "previous": "t1"}   # retried, not cached


def test_internal_paths_refuse_forwarded_requests():
    assert mod.is_internal_request({}, "/internal/auth-counters") is True
    assert mod.is_internal_request({"x-forwarded-for": "1.2.3.4"}, "/internal/auth-counters") is False
    assert mod.is_internal_request({"cf-connecting-ip": "1.2.3.4"}, "/internal/x") is False
    assert mod.is_internal_request({"x-forwarded-for": "1.2.3.4"}, "/mcp") is True


def test_only_real_mcp_traffic_counts():
    assert mod.counts_as_login("/mcp", "claude-code/1") is True
    assert mod.counts_as_login("/mcp/", "node") is True
    assert mod.counts_as_login("/mcp", mod.PROBE_USER_AGENT) is False    # our own probes
    assert mod.counts_as_login("/internal/auth-counters/", "x") is False
    assert mod.counts_as_login("/nope", "x") is False


def test_counters_count_per_slot():
    c = mod.AuthCounters()
    c.hit("current"), c.hit("current"), c.hit("previous"), c.hit(None)
    assert c.snapshot() == {"current": 2, "previous": 1, "unauthorized": 0}


def _run():
    tests = sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v))
    passed = 0
    for name, fn in tests:
        try:
            fn(); print(f"PASS  {name}"); passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # noqa
            print(f"ERROR {name}: {e!r}")
    print(f"\n{passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(_run())
