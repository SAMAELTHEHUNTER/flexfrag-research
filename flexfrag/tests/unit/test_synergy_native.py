from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from flexfrag.experiments import synergy_native as native
from flexfrag.experiments.upstream_baselines import BaselineSourceCheck

LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def observations() -> dict[str, Any]:
    return {
        "protocol": native.PROTOCOL,
        "cases": [
            dict(case_id=key, states=value)
            for key, value in native.declared_oracles().items()
        ],
        "runtime": dict(
            numpy="2.2.6",
            isolated=True,
            dont_write_bytecode=True,
            mapping_alias_installed=True,
            numa_enabled=False,
            numa_guard_access_count=0,
        ),
    }


def audit(passed: bool = True) -> BaselineSourceCheck:
    return BaselineSourceCheck(
        baseline_id="synergy",
        expected_commit=native.SYNERGY_COMMIT,
        verified_file_count=8 if passed else 0,
        source_integrity_passed=passed,
        errors=() if passed else ("modified checkout",),
    )


def test_frozen_inputs_and_oracles_cover_same_eight_cases() -> None:
    inputs = native.fixture_inputs()
    for value, expected in (
        (inputs, "e5d42b60ea6ef83aa68914b6654484307b58bb398b8d6111f921b44be57f980d"),
        (
            native.declared_oracles(),
            "6323e5309d8edecbe54dbb66ac0f4b4a07c5cae5ecf5939be3a5681eaea0db84",
        ),
    ):
        encoded = (json.dumps(value, indent=2) + "\n").encode()
        assert hashlib.sha256(encoded).hexdigest() == expected
    assert [r["case_id"] for r in inputs["cases"]] == list(native.declared_oracles())
    assert len(inputs["cases"]) == 8
    # Editing a caller's copy must not change subsequent runs' protocol.
    inputs["cases"].clear()
    assert len(native.fixture_inputs()["cases"]) == 8


def test_declared_native_component_observations() -> None:
    assert len(native.validate_native_result(observations())) == 8
    rows = native.declared_oracles()
    peer_before, peer_after = rows["peer-fair-reallocation"]
    assert peer_before["jobs"][0]["iterations"] == 5
    assert peer_after["jobs"][0]["iterations"] == 2
    assert peer_after["jobs"][0]["attained_time_s"] == 5
    assert peer_after["available"][:3] == [0, 0, 0]
    assert rows["completion-clipping"][0]["jobs"][0]["iterations"] == 3
    assert rows["two-short-rounds"][-1]["jobs"][0]["iterations"] == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("iterations", 3),
        ("allocation", [1, 4, 100, 100, 0]),
        ("attained_time_s", 0),
        ("speedup", 1),
        ("finished", True),
        ("remaining_fair_s", 35),
        ("remaining_speedup_s", None),
        ("iterations", True),
        ("iterations", float("nan")),
    ],
)
def test_progress_reservation_and_type_mismatches_fail(field: str, value: Any) -> None:
    data = observations()
    data["cases"][0]["states"][0]["jobs"][0][field] = value
    with pytest.raises(ValueError):
        native.validate_native_result(data)


@pytest.mark.parametrize("change", ["duplicate", "missing", "unknown", "extra-key"])
def test_incomplete_or_duplicate_native_cases_fail(change: str) -> None:
    data = observations()
    if change == "duplicate":
        data["cases"][-1] = copy.deepcopy(data["cases"][0])
    elif change == "missing":
        data["cases"].pop()
    elif change == "unknown":
        data["cases"][0]["case_id"] = "unknown"
    else:
        data["cases"][0]["ignored"] = True
    with pytest.raises(ValueError):
        native.validate_native_result(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("numpy", "1.19.0"),
        ("isolated", False),
        ("dont_write_bytecode", False),
        ("mapping_alias_installed", False),
        ("numa_enabled", True),
        ("numa_guard_access_count", 1),
        ("numa_guard_access_count", False),
    ],
)
def test_runtime_controls_fail_closed(field: str, value: Any) -> None:
    data = observations()
    data["runtime"][field] = value
    with pytest.raises(ValueError, match="runtime/compatibility"):
        native.validate_native_result(data)


def prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    fixture = tmp_path / "driver.py"
    fixture.write_text("# fixture\n")
    monkeypatch.setattr(native, "verify_baseline_source", lambda *a: audit())
    return checkout, fixture, tmp_path / "run"


def test_source_failure_prevents_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, directory = prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(native, "verify_baseline_source", lambda *a: audit(False))
    with pytest.raises(ValueError, match="source audit failed"):
        native.run_synergy_fixture(LOCK, checkout, fixture, directory)
    assert not directory.exists()


def test_native_failure_retains_logs_and_after_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, directory = prepare(tmp_path, monkeypatch)

    def fail(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        kwargs["stderr"].write("numpy missing\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("flexfrag.experiments.synergy_native.subprocess.run", fail)
    with pytest.raises(RuntimeError, match="native.stderr"):
        native.run_synergy_fixture(LOCK, checkout, fixture, directory)
    report = json.loads((directory / "execution.json").read_text())
    assert report["success"] is False
    assert report["native_components_executed"] is False
    assert report["source_after"]["source_integrity_passed"] is True
    assert (directory / "native.stderr").read_text() == "numpy missing\n"


def test_success_requires_source_imports_and_never_promotes_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, fixture, directory = prepare(tmp_path, monkeypatch)
    imports_verified = []
    monkeypatch.setattr(
        native, "_verify_imports", lambda *a: imports_verified.append(True)
    )

    def execute(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[1:3] == ["-I", "-B"]
        assert kwargs["cwd"] == directory
        Path(command[-1]).write_text(json.dumps(observations()))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("flexfrag.experiments.synergy_native.subprocess.run", execute)
    report = native.run_synergy_fixture(LOCK, checkout, fixture, directory)
    assert imports_verified == [True]
    assert report["success"] is True
    assert report["case_count"] == 8
    assert report["snapshot_count"] == 11
    assert report["learning_goodput"] is None
    for flag in (
        "full_scheduler_executed",
        "flexfrag_adapter_parity_verified",
        "ready_for_comparison",
    ):
        assert report[flag] is False
    assert (
        report["cases_sha256"]
        == hashlib.sha256((directory / "cases.json").read_bytes()).hexdigest()
    )
    with pytest.raises(FileExistsError):
        native.run_synergy_fixture(LOCK, checkout, fixture, directory)


def test_post_execution_source_change_invalidates_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, fixture, directory = prepare(tmp_path, monkeypatch)
    audits = iter([audit(), audit(False)])
    monkeypatch.setattr(native, "verify_baseline_source", lambda *a: next(audits))
    monkeypatch.setattr(native, "_verify_imports", lambda *a: None)

    def execute(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        Path(command[-1]).write_text(json.dumps(observations()))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("flexfrag.experiments.synergy_native.subprocess.run", execute)
    with pytest.raises(ValueError, match="checkout changed"):
        native.run_synergy_fixture(LOCK, checkout, fixture, directory)
    report = json.loads((directory / "execution.json").read_text())
    assert report["success"] is False
    assert report["source_after"]["source_integrity_passed"] is False


def test_run_directory_cannot_modify_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, _ = prepare(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="outside"):
        native.run_synergy_fixture(LOCK, checkout, fixture, checkout / "run")


def test_imports_require_original_native_modules(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing original native modules"):
        native._verify_imports(observations(), tmp_path)
