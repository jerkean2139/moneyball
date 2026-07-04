"""
Unit-test fixtures.

Goals:
- No live services. Every fixture either uses tempfiles or monkeypatches.
- Each test gets a fresh SQLite DB so tests don't share state.
"""

import os
import sys
import types

import pytest


# ── requests stub for environments without the dependency ──────────────────
# requests is imported at the top of data/odds_client.py. Stub it when not
# available so the strategy modules import cleanly in CI without installing
# the full requirements set. Local dev with requests installed is unaffected.
try:
    import requests  # noqa: F401
except ImportError:
    _req_stub = types.ModuleType("requests")
    _req_stub.get = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("requests stub: real HTTP disabled in tests")
    )
    _req_stub.post = _req_stub.get
    _req_stub.exceptions = types.ModuleType("requests.exceptions")
    _req_stub.exceptions.RequestException = type("RequestException", (Exception,), {})
    sys.modules["requests"] = _req_stub
    sys.modules["requests.exceptions"] = _req_stub.exceptions


# All unit tests are marked implicitly so CI's `-m "not integration"` keeps
# integration tests out of the unit run.
def pytest_collection_modifyitems(config, items):
    for item in items:
        if "unit" in str(item.fspath).split(os.sep):
            item.add_marker(pytest.mark.unit)


# ── Network blocking helper ────────────────────────────────────────────────

@pytest.fixture
def block_network(monkeypatch):
    """
    Make any urllib.request.urlopen call raise immediately.

    Use this to assert that pure logic paths (staking math, edge finding,
    settlement) don't accidentally try to hit the network.
    """
    import urllib.request

    def _boom(*args, **kwargs):
        raise AssertionError("Test attempted to make a real network call")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
