from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.cli.audit_upstream_baselines import main
from flexfrag.experiments.upstream_baselines import (
    BaselineSourceAudit,
    BaselineSourceLock,
    audit_baseline_sources,
    fetch_locked_sources,
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def locked_sources(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    root = tmp_path / "checkouts"
    entries = []
    for name in ("sia", "fgd", "synergy"):
        checkout = root / name
        checkout.mkdir(parents=True)
        git(checkout, "init", "-q")
        (checkout / "policy.txt").write_text("synthetic source " + name)
        git(checkout, "add", ".")
        git(
            checkout,
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        )
        entries.append(
            dict(
                baseline_id=name,
                repository=f"https://github.com/test/{name}",
                commit=git(checkout, "rev-parse", "HEAD"),
                reference_note="synthetic fixture",
                files={
                    "policy.txt": hashlib.sha256(
                        (checkout / "policy.txt").read_bytes()
                    ).hexdigest()
                },
            )
        )
    raw = dict(schema_version="0.1", inspection_date="synthetic", baselines=entries)
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(raw))
    return path, root, raw


def test_source_integrity_does_not_imply_native_execution_or_parity(
    locked_sources: tuple[Path, Path, dict[str, Any]],
) -> None:
    lock, root, _ = locked_sources
    report = audit_baseline_sources(lock, root)
    assert report.all_sources_verified
    assert not report.ready_for_comparison
    assert all(r.verified_file_count == 1 for r in report.baselines)
    assert all(
        not r.native_policy_executed
        and not r.decision_parity_verified
        and not r.ready_for_comparison
        for r in report.baselines
    )
    assert BaselineSourceAudit.model_validate_json(report.model_dump_json()) == report
    raw = report.model_dump()
    raw["ready_for_comparison"] = True
    with pytest.raises(ValidationError):
        BaselineSourceAudit.model_validate(raw)


@pytest.mark.parametrize(
    "fault", ["head", "tracked", "untracked", "missing", "symlink", "absent_checkout"]
)
def test_modified_or_incomplete_sources_fail(
    locked_sources: tuple[Path, Path, dict[str, Any]], tmp_path: Path, fault: str
) -> None:
    lock, root, raw = locked_sources
    checkout = root / "sia"
    if fault == "head":
        raw["baselines"][0]["commit"] = "0" * 40
        lock.write_text(json.dumps(raw))
    elif fault == "tracked":
        (checkout / "policy.txt").write_text("changed")
    elif fault == "untracked":
        (checkout / "unknown.py").write_text("unknown")
    elif fault == "missing":
        (checkout / "policy.txt").unlink()
    elif fault == "symlink":
        outside = tmp_path / "outside.txt"
        outside.write_text((checkout / "policy.txt").read_text())
        (checkout / "policy.txt").unlink()
        (checkout / "policy.txt").symlink_to(outside)
    else:
        checkout.rename(root / "other")
    report = audit_baseline_sources(lock, root)
    assert not report.all_sources_verified
    assert report.baselines[0].errors
    assert all(r.source_integrity_passed for r in report.baselines[1:])


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "x/../y", ".git/config", "x\\y", ".", "x//y"]
)
def test_lock_rejects_escaping_or_ambiguous_source_paths(
    locked_sources: tuple[Path, Path, dict[str, Any]], name: str
) -> None:
    _, _, raw = locked_sources
    raw["baselines"][0]["files"] = {name: "0" * 64}
    with pytest.raises(ValidationError, match="relative normalized"):
        BaselineSourceLock.model_validate(raw)


def test_fetch_refuses_existing_directory_without_changing_it(
    locked_sources: tuple[Path, Path, dict[str, Any]],
) -> None:
    lock, root, _ = locked_sources
    before = (root / "sia/policy.txt").read_bytes()
    with pytest.raises(FileExistsError):
        fetch_locked_sources(lock, root)
    assert (root / "sia/policy.txt").read_bytes() == before


def test_fetch_validates_lock_before_creating_directory(
    locked_sources: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    lock, _, raw = locked_sources
    raw["baselines"][0]["repository"] = "--upload-pack=bad"
    lock.write_text(json.dumps(raw))
    destination = tmp_path / "not-created"
    with pytest.raises(ValidationError):
        fetch_locked_sources(lock, destination)
    assert not destination.exists()


def test_cli_preserves_failure_report_and_returns_nonzero(
    locked_sources: tuple[Path, Path, dict[str, Any]], tmp_path: Path
) -> None:
    lock, root, _ = locked_sources
    output = tmp_path / "report.json"
    args = ["--lock", str(lock), "--checkout-root", str(root), "--output", str(output)]
    assert main(args) == 0
    (root / "fgd/policy.txt").write_text("changed")
    assert main(args) == 1
    report = BaselineSourceAudit.model_validate_json(output.read_text())
    assert not report.all_sources_verified
    assert not report.ready_for_comparison


def test_lock_rejects_duplicate_baselines(
    locked_sources: tuple[Path, Path, dict[str, Any]],
) -> None:
    _, _, raw = locked_sources
    raw["baselines"][2] = raw["baselines"][0]
    with pytest.raises(ValidationError, match="exactly one"):
        BaselineSourceLock.model_validate(raw)
