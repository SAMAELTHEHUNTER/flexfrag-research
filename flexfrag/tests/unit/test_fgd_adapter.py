from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import Allocation, JobRuntimeState, JobSpec, ReplicaPlacement
from flexfrag.experiments.comparison import run_comparison_suite
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.policies import FGDFIFOAdapterPolicy
from flexfrag.policies.fgd_score import (
    FGDNode,
    FGDRequest,
    FGDTarget,
    fragmentation_milli,
    score_fgd_node,
)
from flexfrag.simulator import SimulationState

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def history() -> tuple[FGDTarget, ...]:
    return (
        FGDTarget(
            request=FGDRequest(cpu_millicores=1000, gpu_milli=500, replicas=1),
            probability=1,
        ),
    )


@pytest.mark.parametrize(
    ("free", "cpu", "amount", "replicas", "expected", "indices"),
    [
        ((500, 1000), 4000, 250, 1, 50, (1,)),
        ((250, 1000), 4000, 250, 1, 56, (0,)),
        ((1000, 1000), 4000, 250, 1, 50, (0,)),
        ((1000, 500), 1000, 250, 1, 22, (0,)),
        ((1000, 500), 4000, 250, 1, 50, (0,)),
        ((500, 1000, 1000), 4000, 1000, 2, 50, (1, 2)),
        ((500,), 4000, 250, 1, 43, (0,)),
        ((1000,), 4000, 250, 1, 50, (0,)),
    ],
)
def test_score_port_matches_native_hand_oracles(
    free: tuple[int, ...],
    cpu: int,
    amount: int,
    replicas: int,
    expected: int,
    indices: tuple[int, ...],
) -> None:
    node = FGDNode(
        node_id="node", gpu_type="T4", free_cpu_millicores=cpu, free_gpu_milli=free
    )
    original = node.model_dump()
    result = score_fgd_node(
        node,
        FGDRequest(
            cpu_millicores=1000, gpu_milli=amount, replicas=replicas, gpu_type="T4"
        ),
        history(),
    )
    assert result is not None
    assert (result.score, result.gpu_indices) == (expected, indices)
    assert node.model_dump() == original


@pytest.mark.parametrize(
    ("cpu", "free", "gpu_type"),
    [(999, (1000,), "T4"), (4000, (200,), "T4"), (4000, (1000,), "V100")],
)
def test_infeasible_nodes_do_not_receive_a_placement(
    cpu: int, free: tuple[int, ...], gpu_type: str
) -> None:
    node = FGDNode(
        node_id="n", gpu_type=gpu_type, free_cpu_millicores=cpu, free_gpu_milli=free
    )
    assert (
        score_fgd_node(
            node,
            FGDRequest(cpu_millicores=1000, gpu_milli=250, replicas=1, gpu_type="T4"),
            history(),
        )
        is None
    )


def test_weighted_gpu_history_and_nonmatching_types_have_explicit_fragmentation() -> (
    None
):
    node = FGDNode(
        node_id="n", gpu_type="T4", free_cpu_millicores=4000, free_gpu_milli=(250, 1000)
    )
    other = FGDTarget(
        request=FGDRequest(
            cpu_millicores=1000, gpu_milli=500, replicas=1, gpu_type="V100"
        ),
        probability=0.5,
    )
    targets = (history()[0].model_copy(update={"probability": 0.5}), other)
    assert fragmentation_milli(node, targets) == 750
    with pytest.raises(ValueError, match="sum to one"):
        fragmentation_milli(node, (other,))


def test_unsupported_request_shape_is_rejected() -> None:
    with pytest.raises(ValidationError, match="one shared GPU"):
        FGDRequest(cpu_millicores=1000, gpu_milli=500, replicas=2)
    with pytest.raises(ValidationError, match="single GPU type"):
        FGDRequest(cpu_millicores=1000, gpu_milli=500, replicas=1, gpu_type="T4|V100")


@pytest.mark.parametrize(
    ("example", "completed", "processed", "remaining"),
    [
        ("fixed-work-queue.yaml", 3, 544, 0),
        ("fixed-work-queue-truncated.yaml", 1, 384, 160),
    ],
)
def test_fifo_wrapper_preserves_shared_work_and_completion_semantics(
    example: str, completed: int, processed: int, remaining: int
) -> None:
    scenario = load_scenario(EXAMPLES / example)
    suite = run_comparison_suite([scenario], ["fifo", "fgd_fifo_adapter", "noop"])
    result = suite.scenarios[0].results[1]
    accounting = result.fixed_work_accounting
    assert accounting is not None
    assert accounting.completed_job_count == completed
    assert accounting.observed_processed_samples == processed
    assert accounting.remaining_processed_samples == remaining
    assert result.time_weighted_metrics.estimated_goodput_samples is None
    assert suite.scenarios[0].deltas[0].mean_jct_s_delta == 0
    assert result.pending_times == suite.scenarios[0].results[0].pending_times
    if completed == 3:
        assert {j.job_id: j.completion_time_s for j in result.job_completions.jobs} == {
            "a": 10,
            "b": 14,
            "c": 17,
        }


def placement_state() -> tuple[SimulationState, FGDFIFOAdapterPolicy]:
    scenario = load_scenario(EXAMPLES / "tiny-fixed-work.yaml")
    raw = scenario.submissions[0].job.model_dump()
    raw["configurations"][0].update(
        gpu_milli_per_replica=250, cpu_millicores_per_replica=1000
    )
    job = JobSpec.model_validate({**raw, "job_id": "new"})
    background_raw = deepcopy(raw)
    background_raw["configurations"][0].update(
        gpu_milli_per_replica=500,
        cpu_millicores_per_replica=0,
        memory_mib_per_replica=0,
    )
    background = JobSpec.model_validate({**background_raw, "job_id": "background"})
    cluster = scenario.initial_state.cluster.model_dump()
    node = cluster["nodes"][0]
    node["cpu_millicores"] = 4000
    node["gpus"][0].update(capacity_milli=1000)
    node["gpus"] += ({**node["gpus"][0], "device_id": "gpu-2"},)
    allocation = Allocation(
        allocation_id="existing",
        job_id="background",
        configuration_id=background.configurations[0].configuration_id,
        timestamp_s=0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id=node["node_id"],
                gpu_device_id="gpu-1",
                cpu_millicores=0,
                memory_mib=0,
                gpu_milli=500,
            ),
        ),
        expected_throughput_steps_per_second=1,
        expected_goodput_samples_per_second=None,
    )
    state = SimulationState.model_validate(
        dict(
            evaluation_mode="fixed_work",
            cluster=cluster,
            jobs=(background, job),
            job_states=(
                JobRuntimeState(job_id="background", status="running"),
                JobRuntimeState(job_id="new", status="pending"),
            ),
            active_allocations=(allocation,),
        )
    )
    return state, FGDFIFOAdapterPolicy(scenario.demands)


def test_normalized_round_uses_native_device_order_and_preserves_running_job() -> None:
    state, policy = placement_state()
    original = state.model_dump()
    decision = policy.schedule(state.to_scheduling_round())
    assert decision.allocations[0] == state.active_allocations[0]
    new = next(a for a in decision.allocations if a.job_id == "new")
    assert new.placements[0].gpu_device_id == "gpu-2"
    assert new.attributes["fgd_score"] == 50
    assert not decision.preempt_job_ids
    assert decision.diagnostics["host_memory"] == "wrapper_feasibility_only"
    assert state.model_dump() == original


def test_host_memory_feasibility_does_not_get_dropped_by_native_projection() -> None:
    state, policy = placement_state()
    raw = state.model_dump()
    raw["cluster"]["nodes"][0]["memory_mib"] = 512
    decision = policy.schedule(
        SimulationState.model_validate(raw).to_scheduling_round()
    )
    assert decision.allocations == state.active_allocations
    assert decision.pending_job_ids == ("new",)


@pytest.mark.parametrize(
    "fault", ["elastic", "vram", "reduced_gpu", "cost", "fairness"]
)
def test_wrapper_rejects_unsupported_semantics(fault: str) -> None:
    raw: dict[str, Any] = load_scenario(EXAMPLES / "tiny-fixed-work.yaml").model_dump()
    config = raw["submissions"][0]["job"]["configurations"][0]
    if fault == "elastic":
        raw["submissions"][0]["job"]["configurations"] += (
            {**config, "configuration_id": "other"},
        )
    elif fault == "vram":
        config["gpu_memory_mib_per_replica"] = 1
    elif fault == "reduced_gpu":
        raw["initial_state"]["cluster"]["nodes"][0]["gpus"][0]["capacity_milli"] = 900
    elif fault == "cost":
        raw["restart_cost_s"] = 1
    else:
        raw["max_pending_wait_s"] = 1
    with pytest.raises(ValueError, match="FGD adapter"):
        run_scenario(ExperimentScenario.model_validate(raw), "fgd_fifo_adapter")


@pytest.mark.parametrize("split_nodes", [False, True])
def test_full_gpu_replicas_are_atomic_and_never_spread_across_nodes(
    split_nodes: bool,
) -> None:
    raw = load_scenario(EXAMPLES / "tiny-fixed-work.yaml").model_dump()
    job = raw["submissions"][0]["job"]
    job["max_replicas"] = 2
    job["configurations"][0].update(
        replicas=2, gpu_milli_per_replica=1000, local_batch_size=16
    )
    node = raw["initial_state"]["cluster"]["nodes"][0]
    if split_nodes:
        raw["initial_state"]["cluster"]["nodes"] += ({**node, "node_id": "other"},)
    else:
        node["gpus"] += ({**node["gpus"][0], "device_id": "gpu-2"},)
    result = run_scenario(ExperimentScenario.model_validate(raw), "fgd_fifo_adapter")
    assert result.fixed_work_accounting is not None
    if split_nodes:
        assert result.job_completions.completed_job_count == 0
        assert result.fixed_work_accounting.observed_processed_samples == 0
        assert result.fixed_work_accounting.remaining_processed_samples == 320
    else:
        assert result.job_completions.completed_job_count == 1
        assert result.fixed_work_accounting.observed_processed_samples == 320


def test_node_score_ties_use_documented_node_id_order() -> None:
    raw = load_scenario(EXAMPLES / "tiny-fixed-work.yaml").model_dump()
    node = raw["initial_state"]["cluster"]["nodes"][0]
    node["node_id"] = "z"
    raw["initial_state"]["cluster"]["nodes"] += ({**node, "node_id": "a"},)
    result = run_scenario(ExperimentScenario.model_validate(raw), "fgd_fifo_adapter")
    first = next(
        record.decision
        for record in result.history
        if record.decision and record.decision.allocations
    )
    assert first is not None
    assert first.allocations[0].placements[0].node_id == "a"
