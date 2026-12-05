"""Frozen, separate baseline integration comparisons; not a paper benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import ContractModel
from flexfrag.experiments.comparison import PolicyName, run_comparison_suite
from flexfrag.experiments.scenario import run_scenario

PROTOCOL = "baseline-integration-protocol-v1"
CONTROLS: tuple[PolicyName, ...] = (
    "fifo",
    "reference",
    "bounded",
    "milp",
    "best_fit",
    "noop",
)
ADAPTERS: tuple[PolicyName, ...] = (
    "fgd_fifo_adapter",
    "synergy_tune_adapter",
    "sia_rigid_adapter",
)
FIXTURES = {
    "fgd_fifo_adapter": ("fixed-work-queue", "fixed-work-queue-truncated"),
    "synergy_tune_adapter": (
        "synergy-fixed-work-queue",
        "synergy-fixed-work-queue-truncated",
    ),
    "sia_rigid_adapter": (
        "sia-rigid-fixed-work-queue",
        "sia-rigid-fixed-work-queue-truncated",
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(package_root: Path) -> str:
    """SHA256 of sorted relative Python names and each file SHA256 (UTF-8 lines)."""
    root = package_root / "src"
    paths = sorted(root.rglob("*.py"))
    if not paths:
        raise ValueError("missing FlexFrag Python source tree")
    payload = "".join(f"{p.relative_to(root).as_posix()} {digest(p)}\n" for p in paths)
    return hashlib.sha256(payload.encode()).hexdigest()


class ProtocolCase(ContractModel):
    adapter: Literal["fgd_fifo_adapter", "synergy_tune_adapter", "sia_rigid_adapter"]
    scenario: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class BaselineProtocol(ContractModel):
    protocol_id: Literal["baseline-integration-protocol-v1"]
    evidence_class: Literal["synthetic_integration_only"]
    progress: Literal["shared_continuous_fixed_work"]
    transition_delays: Literal["zero"]
    aggregation: Literal["none"]
    baseline: Literal["fifo"]
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    upstream_lock_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cases: tuple[ProtocolCase, ...]

    @model_validator(mode="after")
    def frozen_membership(self) -> BaselineProtocol:
        expected = {
            (adapter, f"examples/{name}.yaml")
            for adapter, names in FIXTURES.items()
            for name in names
        }
        actual = {(case.adapter, case.scenario) for case in self.cases}
        if actual != expected or len(self.cases) != len(expected):
            raise ValueError(
                "protocol requires exactly the six declared adapter fixtures"
            )
        return self


def execute_protocol(
    protocol_path: Path, package_root: Path, output_dir: Path
) -> dict[str, object]:
    """Preflight all inputs, then retain separate suites and explicit exclusions.

    Unexpected adapter acceptance, required-policy errors and accounting failures
    abort the run. Partial comparisons can remain for diagnosis; report.json is
    created only after the complete protocol succeeds. Output directories are new.
    """
    protocol = BaselineProtocol.model_validate_json(protocol_path.read_text())
    if source_digest(package_root) != protocol.source_sha256:
        raise ValueError(
            "protocol source digest mismatch; review and version a new freeze"
        )
    upstream_lock = package_root.parent / "setup/upstream-baselines.lock.json"
    if digest(upstream_lock) != protocol.upstream_lock_sha256:
        raise ValueError("upstream source lock digest mismatch")
    prepared = []
    for case in protocol.cases:
        path = package_root / case.scenario
        if digest(path) != case.sha256:
            raise ValueError(f"frozen scenario digest mismatch: {case.scenario}")
        scenario = load_scenario(path)
        if scenario.initial_state.evaluation_mode != "fixed_work":
            raise ValueError("protocol requires fixed work")
        if scenario.initial_state.active_allocations:
            raise ValueError("protocol fixtures must start without allocations")
        for job in (
            *scenario.initial_state.jobs,
            *(e.job for e in scenario.submissions),
        ):
            if not job.preserve_effective_batch:
                raise ValueError("protocol requires preserved effective batches")
            for config in job.configurations:
                rate = config.predicted_throughput_steps_per_second
                if (
                    rate is None
                    or rate <= 0
                    or config.predicted_goodput_samples_per_second is not None
                ):
                    raise ValueError(
                        "protocol needs positive explicit throughput "
                        "and null learning goodput"
                    )
        prepared.append((case, scenario))
    output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for case, scenario in prepared:
        policies = (*CONTROLS, case.adapter)
        suite = run_comparison_suite((scenario,), policies, baseline_policy="fifo")
        results = suite.scenarios[0].results
        for result in results:
            accounting = result.fixed_work_accounting
            if (
                accounting is None
                or result.time_weighted_metrics.estimated_goodput_samples is not None
            ):
                raise ValueError(
                    "missing fixed-work accounting or non-null learning goodput"
                )
            if not math.isclose(
                accounting.initial_processed_samples
                + accounting.observed_processed_samples
                + accounting.remaining_processed_samples,
                accounting.target_processed_samples,
                rel_tol=1e-9,
                abs_tol=1e-6,
            ):
                raise ValueError("fixed-work conservation failed")
        destination = f"{scenario.scenario_id}.json"
        (output_dir / destination).write_text(suite.model_dump_json(indent=2) + "\n")
        exclusions = []
        for other in ADAPTERS:
            if other == case.adapter:
                continue
            try:
                run_scenario(scenario, other)
            except ValueError as error:
                expected_errors = {
                    "fgd_fifo_adapter": (
                        "FGD adapter requires one fixed configuration per job"
                    ),
                    "synergy_tune_adapter": (
                        "Synergy adapter needs explicit scenario settings"
                    ),
                    "sia_rigid_adapter": (
                        "Sia rigid adapter needs explicit scenario settings"
                    ),
                }
                if str(error) != expected_errors[other]:
                    raise ValueError(
                        f"unexpected exclusion error for {other}"
                    ) from error
                exclusions.append(
                    {
                        "policy": other,
                        "status": "expected_rejection",
                        "error": str(error),
                    }
                )
            else:
                raise ValueError(
                    f"unexpected cross-domain acceptance: {other}; review protocol"
                )
        records.append(
            {
                "scenario": case.scenario,
                "scenario_sha256": case.sha256,
                "adapter": case.adapter,
                "policies": list(policies),
                "comparison": destination,
                "comparison_sha256": digest(output_dir / destination),
                "excluded_adapter_probes": exclusions,
            }
        )
    report: dict[str, object] = {
        "protocol_id": PROTOCOL,
        "protocol_sha256": digest(protocol_path),
        "source_sha256": protocol.source_sha256,
        "upstream_lock_sha256": protocol.upstream_lock_sha256,
        "runtime": {
            "python": platform.python_version(),
            "packages": {
                name: version(name) for name in ("pulp", "pydantic", "pyyaml")
            },
        },
        "evidence_class": protocol.evidence_class,
        "progress": protocol.progress,
        "aggregation": None,
        "overall_ranking": None,
        "native_evidence_revalidated": False,
        "full_scheduler_parity": False,
        "physical_validation": False,
        "paper_benchmark_ready": False,
        "required_policy_runs": len(records) * 7,
        "expected_cross_domain_rejections": len(records) * 2,
        "cases": records,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
