"""Central guard for benchmark use; unresolved source rights stop before data reads."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def _verify_private_repository(repository: str) -> None:
    """Fail closed unless authenticated GitHub CLI confirms the target repository is private."""
    try:
        result = subprocess.run(
            ["gh", "repo", "view", repository, "--json", "nameWithOwner,isPrivate,url"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PermissionError(
            "Cannot verify the required private GitHub repository with the authenticated gh CLI"
        ) from exc
    if result.returncode != 0:
        raise PermissionError(
            "Private-repository verification failed through gh CLI; benchmark access is blocked"
        )
    try:
        details = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise PermissionError("gh CLI returned invalid repository visibility data") from exc
    if (
        details.get("nameWithOwner", "").casefold() != repository.casefold()
        or details.get("isPrivate") is not True
    ):
        raise PermissionError(
            f"Repository {repository} is not verified private; benchmark access is blocked"
        )


def require_benchmark_authorization(
    repo_root: Path, dataset: str, *, config: dict | None = None
) -> dict:
    if any(
        os.getenv(k)
        for k in (
            "COLAB_RELEASE_TAG",
            "COLAB_BACKEND_VERSION",
            "COLAB_GPU",
            "XAI_HOSTED",
            "GITHUB_ACTIONS",
        )
    ):
        raise PermissionError("Benchmark processing requires a private local runtime")
    if config is None:
        config = json.loads((repo_root / "configs/benchmarks.json").read_text(encoding="utf-8"))
    entry = config["datasets"][dataset]
    authorization = entry.get("authorization_record", {})
    repository_access = config.get("repository_access", {})
    owner_scope = authorization.get("project_owner_attestation", {})
    required_operations = {
        "private local training",
        "local development validation",
        "local fixed-test evaluation",
        "upload aggregate experimental metrics, plots, and reports to the private repository",
    }
    recorded_operations = set(owner_scope.get("approved_operations", []))
    denied_operations = set(owner_scope.get("not_authorized", []))
    required_denials = {
        "public dataset redistribution",
        "public model-weight or checkpoint distribution",
        "cloud upload",
        "publication outside the private repository",
    }
    pins = authorization.get("covered_bundle_pins", {})
    pinned_versions_match = {source: pins.get(source) for source in config.get("sources", {})} == {
        source: details.get("revision") for source, details in config.get("sources", {}).items()
    }
    if (
        entry.get("research_use_status") != "verified"
        or not entry.get("use_evidence")
        or authorization.get("authorization_status") != "approved_for_private_repository_use"
        or not authorization.get("approval_date")
        or not authorization.get("approving_authority")
        or not required_operations.issubset(recorded_operations)
        or not required_denials.issubset(denied_operations)
        or dataset not in owner_scope.get("datasets", [])
        or not authorization.get("email_subject")
        or not authorization.get("approval_statement")
        or not authorization.get("private_repository_condition")
        or not authorization.get("evidence_reference")
        or not pinned_versions_match
        or repository_access.get("repository") != "HassanG04/xai-gat-dta"
        or repository_access.get("required_visibility") != "private"
        or repository_access.get("must_verify_before_each_benchmark_access") is not True
        or repository_access.get("verification_command")
        != "gh repo view HassanG04/xai-gat-dta --json nameWithOwner,isPrivate,url"
    ):
        raise PermissionError(
            f"{dataset} lacks a complete private-repository authorization record; benchmark access is blocked"
        )
    _verify_private_repository(repository_access["repository"])
    return entry
