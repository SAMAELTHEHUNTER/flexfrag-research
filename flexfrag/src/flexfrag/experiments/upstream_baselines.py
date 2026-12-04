"""Read-only source verification; does not execute or certify native baselines."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel

BaselineID = Literal["sia", "fgd", "synergy"]


class BaselineSource(ContractModel):
    baseline_id: BaselineID
    repository: str = Field(
        pattern=r"^https://github\.com/[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+$"
    )
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    reference_note: str
    files: dict[str, str] = Field(min_length=1)

    @model_validator(mode="after")
    def safe_files(self) -> BaselineSource:
        for name, digest in self.files.items():
            path = PurePosixPath(name)
            if (
                not name
                or path.is_absolute()
                or ".." in path.parts
                or ".git" in path.parts
                or "\\" in name
                or path.as_posix() != name
                or name == "."
            ):
                raise ValueError(
                    "reviewed source paths must be relative normalized files"
                )
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("invalid SHA256 source digest")
        return self


class BaselineSourceLock(ContractModel):
    scope: Literal["source_integrity_only"] = "source_integrity_only"
    inspection_date: str
    baselines: tuple[BaselineSource, ...]

    @model_validator(mode="after")
    def complete_set(self) -> BaselineSourceLock:
        if len(self.baselines) != 3 or {b.baseline_id for b in self.baselines} != {
            "sia",
            "fgd",
            "synergy",
        }:
            raise ValueError("lock requires exactly one Sia, FGD and Synergy source")
        return self


class BaselineSourceCheck(ContractModel):
    baseline_id: BaselineID
    expected_commit: str
    observed_commit: str | None = None
    verified_file_count: int = Field(ge=0)
    source_integrity_passed: bool
    errors: tuple[str, ...] = ()
    # Source integrity cannot be promoted into execution or behavioral parity.
    native_policy_executed: Literal[False] = False
    decision_parity_verified: Literal[False] = False
    ready_for_comparison: Literal[False] = False


class BaselineSourceAudit(ContractModel):
    scope: Literal["source_integrity_only"] = "source_integrity_only"
    lock_sha256: str
    all_sources_verified: bool
    baselines: tuple[BaselineSourceCheck, ...]
    ready_for_comparison: Literal[False] = False


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.stdout.strip()


def verify_baseline_source(spec: BaselineSource, checkout: Path) -> BaselineSourceCheck:
    errors = []
    observed = None
    verified = 0
    try:
        root = checkout.resolve(strict=True)
        top = Path(_git(root, "rev-parse", "--show-toplevel")).resolve()
        if top != root:
            raise ValueError("checkout must be a repository root")
        observed = _git(root, "rev-parse", "HEAD")
        if observed != spec.commit:
            errors.append("HEAD differs from locked commit")
        if _git(root, "status", "--porcelain", "--untracked-files=all"):
            errors.append("checkout has tracked changes or nonignored untracked files")
        for relative, expected in spec.files.items():
            path = root / relative
            # No archive-controlled escape or symlink indirection into other files.
            if (
                path.resolve().is_relative_to(root)
                and not any(
                    part.is_symlink() for part in (path, *path.parents) if part != root
                )
                and path.is_file()
            ):
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual == expected:
                    verified += 1
                else:
                    errors.append("source digest mismatch: " + relative)
            else:
                errors.append("missing or indirect source file: " + relative)
    except (OSError, ValueError, subprocess.SubprocessError):
        errors.append("checkout unavailable or Git inspection failed")
    return BaselineSourceCheck(
        baseline_id=spec.baseline_id,
        expected_commit=spec.commit,
        observed_commit=observed,
        verified_file_count=verified,
        source_integrity_passed=not errors,
        errors=tuple(errors),
    )


def audit_baseline_sources(lock_path: Path, checkout_root: Path) -> BaselineSourceAudit:
    raw = lock_path.read_bytes()
    lock = BaselineSourceLock.model_validate_json(raw)
    checks = tuple(
        verify_baseline_source(spec, checkout_root / spec.baseline_id)
        for spec in lock.baselines
    )
    return BaselineSourceAudit(
        lock_sha256=hashlib.sha256(raw).hexdigest(),
        all_sources_verified=all(check.source_integrity_passed for check in checks),
        baselines=checks,
    )


def fetch_locked_sources(lock_path: Path, checkout_root: Path) -> None:
    """Fetch exact commits into a new directory; never reuse an existing checkout."""
    lock = BaselineSourceLock.model_validate_json(lock_path.read_bytes())
    checkout_root.mkdir(parents=True, exist_ok=False)
    for spec in lock.baselines:
        checkout = checkout_root / spec.baseline_id
        commands = (
            ["git", "init", "-q", str(checkout)],
            ["git", "-C", str(checkout), "remote", "add", "origin", spec.repository],
            [
                "git",
                "-C",
                str(checkout),
                "fetch",
                "--depth",
                "1",
                "origin",
                spec.commit,
            ],
            ["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"],
        )
        for command in commands:
            subprocess.run(command, check=True, timeout=120)
