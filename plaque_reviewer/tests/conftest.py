"""Shared test configuration for the plaque_reviewer suite.

The reviewer serves only this computer: it accepts the local host names and
loopback client addresses. Starlette's TestClient connects as host
"testserver" from client "testclient", so every test explicitly allows those
two names here, through the same settings an operator would use. Nothing in
the production allowlists names the test client.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _allow_test_client(monkeypatch):
    monkeypatch.setenv("PLAQUE_REVIEWER_ALLOWED_HOSTS", "testserver")
    monkeypatch.setenv("PLAQUE_REVIEWER_ALLOWED_CLIENTS", "testclient")
    # An access token left in the developer's shell must not change what the
    # tests see.
    monkeypatch.delenv("PLAQUE_REVIEWER_ACCESS_TOKEN", raising=False)
