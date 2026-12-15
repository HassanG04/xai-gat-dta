"""No GUI is needed for CPU rendering tests."""

import os

os.environ["MPLBACKEND"] = "Agg"

import pytest


@pytest.fixture(autouse=True)
def isolated_local_checks(monkeypatch):
    # The tests mock private visibility and exercise the local path with synthetic data.
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("XAI_DATA_PARENT", raising=False)
