"""Compare the constrained Python score port against retained native evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from flexfrag.experiments.fgd_native import FGD_COMMIT, GO_VERSION, parse_fgd_fixture
from flexfrag.policies.fgd_score import FGDNode, FGDRequest, FGDTarget, score_fgd_node


def verify_fgd_parity(native_directory: Path, fixture: Path) -> dict[str, Any]:
    report_bytes = (native_directory / "execution.json").read_bytes()
    native = json.loads(report_bytes)
    if (
        native.get("success") is not True
        or native.get("native_score_helper_executed") is not True
        or native.get("scope") != "native_fgd_score_helper_fixture"
        or native.get("upstream_commit") != FGD_COMMIT
        or native.get("go_version") != GO_VERSION
    ):
        raise ValueError("native evidence is not a successful reviewed FGD helper run")
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != native["fixture_sha256"]:
        raise ValueError("native fixture bytes differ from the supplied source")
    for key in ("source_before", "source_after"):
        source = native[key]
        if (
            source["source_integrity_passed"] is not True
            or source["observed_commit"] != FGD_COMMIT
            or source["expected_commit"] != FGD_COMMIT
        ):
            raise ValueError("native evidence has no matching source audit")
    for name in ("go-test.jsonl", "go-test.stderr"):
        digest = hashlib.sha256((native_directory / name).read_bytes()).hexdigest()
        if digest != native["log_sha256"][name]:
            raise ValueError("native log digest mismatch: " + name)
    rows = parse_fgd_fixture((native_directory / "go-test.jsonl").read_text())
    if rows != native["cases"]:
        raise ValueError("native report and retained log observations disagree")
    history = (
        FGDTarget(
            request=FGDRequest(cpu_millicores=1000, gpu_milli=500, replicas=1),
            probability=1.0,
        ),
    )
    compared = []
    for row in rows:
        node = FGDNode(
            node_id=row["case_id"],
            gpu_type="T4",
            free_cpu_millicores=row["free_cpu_milli"],
            free_gpu_milli=tuple(row["free_gpu_milli"]),
        )
        request = FGDRequest(
            cpu_millicores=1000,
            gpu_milli=row["request_gpu_milli"],
            replicas=row["replicas"],
            gpu_type="T4",
        )
        score = score_fgd_node(node, request, history)
        if (
            score is None
            or score.score != row["score"]
            or "-".join(str(i) for i in score.gpu_indices) != row["gpu_ids"]
            or score.fragmentation_before_milli != row["fragmentation_before_milli"]
        ):
            raise ValueError("Python/native FGD mismatch: " + row["case_id"])
        compared.append(score.model_dump(mode="json"))
    return dict(
        success=True,
        scope="eight_recorded_fgd_score_device_cases",
        case_count=len(compared),
        native_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        fixture_sha256=native["fixture_sha256"],
        upstream_commit=FGD_COMMIT,
        score_port_sha256=hashlib.sha256(
            Path(__file__).parents[1].joinpath("policies/fgd_score.py").read_bytes()
        ).hexdigest(),
        native_component_parity_verified=True,
        native_kubernetes_scheduler_executed=False,
        full_scheduler_parity_verified=False,
        ready_for_paper_comparison=False,
        cases=compared,
    )
