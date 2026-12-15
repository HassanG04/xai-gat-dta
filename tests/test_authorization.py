import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from xai_gat_dta.data.authorization import require_benchmark_authorization


@pytest.mark.parametrize("is_private", [False, True])
def test_benchmark_gate_requires_live_private_repository_check(monkeypatch, is_private):
    calls = []

    def fake_run(arguments, **kwargs):
        calls.append((arguments, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "nameWithOwner": "HassanG04/xai-gat-dta",
                "isPrivate": is_private,
                "url": "https://github.com/HassanG04/xai-gat-dta",
            }),
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    if is_private:
        entry = require_benchmark_authorization(Path.cwd(), "davis")
        assert entry["research_use_status"] == "verified"
    else:
        with pytest.raises(PermissionError, match="not verified private"):
            require_benchmark_authorization(Path.cwd(), "davis")
    assert calls[0][0] == [
        "gh", "repo", "view", "HassanG04/xai-gat-dta", "--json", "nameWithOwner,isPrivate,url"
    ]


def test_benchmark_gate_fails_closed_when_gh_is_unavailable(monkeypatch):
    def fail_to_start(*args, **kwargs):
        raise FileNotFoundError("gh")

    monkeypatch.setattr(subprocess, "run", fail_to_start)
    with pytest.raises(PermissionError, match="Cannot verify the required private"):
        require_benchmark_authorization(Path.cwd(), "davis")
