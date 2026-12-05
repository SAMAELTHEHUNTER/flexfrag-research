from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from flexfrag.experiments import sia_fixed_batch as sia
from flexfrag.experiments.upstream_baselines import BaselineSourceCheck

LOCK = Path(__file__).resolve().parents[3] / "setup/upstream-baselines.lock.json"


def observations() -> dict[str, Any]:
    return dict(
        protocol=sia.PROTOCOL,
        cases=[
            dict(case_id=key, **value)
            for key, value in sia.declared_batch_oracles().items()
        ],
        runtime=dict(
            versions=sia.PINS,
            python_major_minor=[3, 10],
            isolated=True,
            dont_write_bytecode=True,
            source_patches=False,
        ),
    )


def test_frozen_batch_inputs_and_hand_calculated_outcomes() -> None:
    rows = sia.validate_batch_result(observations())
    assert len(rows) == 13
    assert sum(r["common_fixed_work_batch_eligible"] for r in rows) == 7
    assert rows[5]["atomic_batch"] == 16
    assert rows[5]["accumulation_steps"] == 6
    assert rows[5]["effective_batch"] == 336
    assert rows[5]["common_fixed_work_batch_eligible"] is False
    assert rows[10]["effective_batch"] == 321
    raw = json.dumps(sia.fixed_batch_inputs(), indent=2) + "\n"
    assert hashlib.sha256(raw.encode()).hexdigest() == (
        "5fe6e49e7e34befa49b9987b8a700c405f8e10dac3174efc11d891b80c401e7a"
    )


def test_same_throughput_does_not_determine_learning_goodput() -> None:
    rows = sia.declared_batch_oracles()
    primary, contrast = rows["batch-05"], rows["statistics-contrast"]
    assert (
        primary["synthetic_throughput_samples_s"]
        == contrast["synthetic_throughput_samples_s"]
        == 42
    )
    assert primary["synthetic_goodput_samples_s"] == 40
    assert contrast["synthetic_goodput_samples_s"] == 42
    assert primary["normalized_speedup"] != contrast["normalized_speedup"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("atomic_batch", 17),
        ("accumulation_steps", 5),
        ("effective_batch", 320),
        ("synthetic_throughput_samples_s", 40),
        ("synthetic_efficiency", 1),
        ("synthetic_goodput_samples_s", 42),
        ("uncached_goodput", 42),
        ("normalized_speedup", 1),
        ("atomic_batch", True),
        ("synthetic_efficiency", float("nan")),
    ],
)
def test_native_batch_or_numeric_mismatch_fails(field: str, value: Any) -> None:
    data = observations()
    data["cases"][5][field] = value
    with pytest.raises(ValueError, match="oracle mismatch"):
        sia.validate_batch_result(data)


@pytest.mark.parametrize("mutation", ["duplicate", "count", "protocol", "runtime"])
def test_incomplete_or_wrong_native_result_is_rejected(mutation: str) -> None:
    data = copy.deepcopy(observations())
    if mutation == "duplicate":
        data["cases"][-1] = data["cases"][0]
    elif mutation == "count":
        data["cases"].pop()
    elif mutation == "protocol":
        data["protocol"] = "other"
    else:
        data["runtime"]["source_patches"] = True
    with pytest.raises(ValueError):
        sia.validate_batch_result(data)


def audit(passed: bool = True) -> BaselineSourceCheck:
    return BaselineSourceCheck(
        baseline_id="sia",
        expected_commit=sia.SIA_COMMIT,
        verified_file_count=8 if passed else 0,
        source_integrity_passed=passed,
        errors=() if passed else ("modified checkout",),
    )


def setup_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, Path]:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    fixture = tmp_path / "driver.py"
    fixture.write_text("# fixture\n")
    target = tmp_path / "base-python"
    target.write_text("# not executed in these orchestration tests\n")
    binary = tmp_path / "dedicated-venv/bin/python"
    binary.parent.mkdir(parents=True)
    binary.symlink_to(target)
    monkeypatch.setattr(sia, "verify_baseline_source", lambda *a: audit())
    return checkout, fixture, binary, tmp_path / "run"


def test_venv_entry_path_is_preserved_and_failure_retains_source_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout, fixture, binary, directory = setup_run(tmp_path, monkeypatch)

    def fail(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert command[0] == str(binary)
        assert command[0] != str(binary.resolve())
        assert command[1:3] == ["-I", "-B"]
        kwargs["stderr"].write("missing optional dependency\n")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("flexfrag.experiments.sia_fixed_batch.subprocess.run", fail)
    with pytest.raises(RuntimeError, match="retained native.stderr"):
        sia.run_sia_batch_fixture(LOCK, checkout, fixture, binary, directory)
    report = json.loads((directory / "execution.json").read_bytes())
    assert report["success"] is False
    assert report["source_after"]["source_integrity_passed"] is True
    assert report["measured_learning_goodput"] is None
    assert report["mip_solver_executed"] is False
    assert report["full_scheduler_executed"] is False
    with pytest.raises(FileExistsError):
        sia.run_sia_batch_fixture(LOCK, checkout, fixture, binary, directory)


def test_bad_source_prevents_native_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout, fixture, binary, directory = setup_run(tmp_path, monkeypatch)
    monkeypatch.setattr(sia, "verify_baseline_source", lambda *a: audit(False))
    with pytest.raises(ValueError, match="source audit failed"):
        sia.run_sia_batch_fixture(LOCK, checkout, fixture, binary, directory)
    assert not directory.exists()
