import math

import pytest
from pydantic import ValidationError

from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    SchedulingDecision,
    SchedulingRound,
)


def make_cluster() -> ClusterSpec:
    return ClusterSpec(
        cluster_id="cluster-1",
        nodes=(
            NodeSpec(
                node_id="node-1",
                cpu_millicores=8000,
                memory_mib=32768,
                gpus=(
                    GPUDeviceSpec(
                        device_id="gpu-0",
                        gpu_type="a100",
                        memory_mib=40960,
                    ),
                ),
            ),
        ),
    )


def make_job(
    job_id: str = "job-1",
    *,
    submission_time_s: float = 0.0,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        application="bert",
        submission_time_s=submission_time_s,
        total_steps=10000,
        configurations=(
            JobConfiguration(
                configuration_id="config-1",
                gpu_type="a100",
                replicas=1,
                gpu_milli_per_replica=500,
                cpu_millicores_per_replica=2000,
                memory_mib_per_replica=4096,
                global_batch_size=128,
                local_batch_size=128,
                predicted_throughput_steps_per_second=10.0,
                predicted_goodput_samples_per_second=1000.0,
            ),
        ),
    )


def make_state(
    job_id: str = "job-1",
    *,
    status: str = "pending",
    completed_steps: float = 0.0,
    last_transition_time_s: float | None = None,
) -> JobRuntimeState:
    return JobRuntimeState.model_validate(
        {
            "job_id": job_id,
            "status": status,
            "completed_steps": completed_steps,
            "last_transition_time_s": last_transition_time_s,
        }
    )


def make_allocation(
    job_id: str = "job-1",
    *,
    allocation_id: str = "allocation-1",
    gpu_milli: int = 500,
) -> Allocation:
    return Allocation(
        allocation_id=allocation_id,
        job_id=job_id,
        configuration_id="config-1",
        timestamp_s=60.0,
        placements=(
            ReplicaPlacement(
                replica_index=0,
                node_id="node-1",
                gpu_device_id="gpu-0",
                cpu_millicores=2000,
                memory_mib=4096,
                gpu_milli=gpu_milli,
            ),
        ),
        expected_throughput_steps_per_second=10.0,
        expected_goodput_samples_per_second=1000.0,
    )


def make_round(
    *,
    jobs: tuple[JobSpec, ...] | None = None,
    states: tuple[JobRuntimeState, ...] | None = None,
    allocations: tuple[Allocation, ...] = (),
    timestamp_s: float = 60.0,
) -> SchedulingRound:
    if jobs is None:
        jobs = (make_job(),)
    if states is None:
        states = (make_state(),)

    return SchedulingRound(
        round_id="round-1",
        timestamp_s=timestamp_s,
        cluster=make_cluster(),
        jobs=jobs,
        job_states=states,
        active_allocations=allocations,
    )


def test_pending_scheduling_round_is_valid() -> None:
    scheduling_round = make_round()

    assert scheduling_round.job_states[0].status == "pending"
    assert scheduling_round.active_allocations == ()


def test_running_scheduling_round_is_valid() -> None:
    scheduling_round = make_round(
        states=(make_state(status="running"),),
        allocations=(make_allocation(),),
    )

    assert scheduling_round.job_states[0].status == "running"
    assert len(scheduling_round.active_allocations) == 1


def test_runtime_state_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        make_state(status="unknown")


def test_runtime_state_rejects_negative_progress() -> None:
    with pytest.raises(ValidationError):
        make_state(completed_steps=-1.0)


def test_round_rejects_duplicate_jobs() -> None:
    job = make_job()

    with pytest.raises(ValidationError, match="duplicate job IDs"):
        make_round(
            jobs=(job, job),
            states=(
                make_state(),
                make_state(),
            ),
        )


def test_round_rejects_duplicate_job_states() -> None:
    with pytest.raises(ValidationError, match="duplicate job-state IDs"):
        make_round(
            jobs=(
                make_job("job-1"),
                make_job("job-2"),
            ),
            states=(
                make_state("job-1"),
                make_state("job-1"),
            ),
        )


def test_round_requires_state_for_every_job() -> None:
    with pytest.raises(
        ValidationError,
        match="exactly one state",
    ):
        make_round(
            jobs=(
                make_job("job-1"),
                make_job("job-2"),
            ),
            states=(make_state("job-1"),),
        )


def test_round_requires_allocation_for_running_job() -> None:
    with pytest.raises(
        ValidationError,
        match="running jobs and active allocations must match",
    ):
        make_round(states=(make_state(status="running"),))


def test_round_rejects_allocation_for_pending_job() -> None:
    with pytest.raises(
        ValidationError,
        match="running jobs and active allocations must match",
    ):
        make_round(allocations=(make_allocation(),))


def test_round_rejects_future_job_submission() -> None:
    with pytest.raises(
        ValidationError,
        match="has not been submitted yet",
    ):
        make_round(
            jobs=(make_job(submission_time_s=120.0),),
            timestamp_s=60.0,
        )


def test_round_rejects_excess_completed_work() -> None:
    with pytest.raises(
        ValidationError,
        match="exceeds its total work",
    ):
        make_round(
            states=(make_state(completed_steps=10001.0),),
        )


def test_round_rejects_future_transition_time() -> None:
    with pytest.raises(
        ValidationError,
        match="future transition time",
    ):
        make_round(
            states=(make_state(last_transition_time_s=120.0),),
        )


def test_round_json_round_trip() -> None:
    scheduling_round = make_round(
        states=(make_state(status="running"),),
        allocations=(make_allocation(),),
    )

    restored = SchedulingRound.model_validate_json(
        scheduling_round.model_dump_json()
    )

    assert restored == scheduling_round


def test_valid_scheduling_decision() -> None:
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id="round-1",
        timestamp_s=60.0,
        allocations=(make_allocation(),),
        objective_components={
            "goodput": 1000.0,
            "fragmentation_penalty": -5.0,
        },
    )

    assert decision.allocations[0].job_id == "job-1"


def test_decision_rejects_duplicate_allocation_ids() -> None:
    with pytest.raises(
        ValidationError,
        match="duplicate allocation IDs",
    ):
        SchedulingDecision(
            decision_id="decision-1",
            round_id="round-1",
            timestamp_s=60.0,
            allocations=(
                make_allocation(
                    "job-1",
                    allocation_id="duplicate",
                ),
                make_allocation(
                    "job-2",
                    allocation_id="duplicate",
                ),
            ),
        )


def test_decision_rejects_multiple_allocations_per_job() -> None:
    with pytest.raises(
        ValidationError,
        match="allocates a job more than once",
    ):
        SchedulingDecision(
            decision_id="decision-1",
            round_id="round-1",
            timestamp_s=60.0,
            allocations=(
                make_allocation(allocation_id="allocation-1"),
                make_allocation(allocation_id="allocation-2"),
            ),
        )


def test_decision_rejects_duplicate_preemptions() -> None:
    with pytest.raises(
        ValidationError,
        match="duplicate preemptions",
    ):
        SchedulingDecision(
            decision_id="decision-1",
            round_id="round-1",
            timestamp_s=60.0,
            preempt_job_ids=("job-1", "job-1"),
        )


def test_decision_rejects_conflicting_actions() -> None:
    with pytest.raises(
        ValidationError,
        match="both allocated and pending",
    ):
        SchedulingDecision(
            decision_id="decision-1",
            round_id="round-1",
            timestamp_s=60.0,
            allocations=(make_allocation(),),
            pending_job_ids=("job-1",),
        )


@pytest.mark.parametrize(
    "invalid_value",
    [math.inf, -math.inf, math.nan],
)
def test_decision_rejects_nonfinite_objective(
    invalid_value: float,
) -> None:
    with pytest.raises(ValidationError, match="must be finite"):
        SchedulingDecision(
            decision_id="decision-1",
            round_id="round-1",
            timestamp_s=60.0,
            objective_components={"goodput": invalid_value},
        )


def test_decision_rejects_blank_objective_name() -> None:
    with pytest.raises(
        ValidationError,
        match="names cannot be empty",
    ):
        SchedulingDecision(
            decision_id="decision-1",
            round_id="round-1",
            timestamp_s=60.0,
            objective_components={"   ": 1.0},
        )


def test_decision_json_round_trip() -> None:
    decision = SchedulingDecision(
        decision_id="decision-1",
        round_id="round-1",
        timestamp_s=60.0,
        pending_job_ids=("job-1",),
        objective_components={"goodput": 0.0},
    )

    restored = SchedulingDecision.model_validate_json(
        decision.model_dump_json()
    )

    assert restored == decision


@pytest.mark.parametrize("end_time_s", [50.0, 60.0, 90.0])
def test_round_accepts_transition_delay(end_time_s: float) -> None:
    state = JobRuntimeState(
        job_id="job-1",
        status="running",
        last_transition_time_s=50.0,
        transition_end_time_s=end_time_s,
    )
    scheduling_round = make_round(
        states=(state,),
        allocations=(make_allocation(),),
    )

    restored = SchedulingRound.model_validate_json(
        scheduling_round.model_dump_json()
    )

    assert restored == scheduling_round
    assert restored.job_states[0].transition_end_time_s == end_time_s


@pytest.mark.parametrize("status", ["pending", "completed", "failed"])
def test_round_rejects_delay_for_nonrunning_job(status: str) -> None:
    state = JobRuntimeState.model_validate(
        {
            "job_id": "job-1",
            "status": status,
            "last_transition_time_s": 50.0,
            "transition_end_time_s": 70.0,
        }
    )

    with pytest.raises(ValidationError, match="while it is not running"):
        make_round(states=(state,))


def test_round_rejects_delay_without_start_time() -> None:
    state = JobRuntimeState(
        job_id="job-1",
        status="running",
        transition_end_time_s=70.0,
    )

    with pytest.raises(
        ValidationError,
        match="without a transition start time",
    ):
        make_round(
            states=(state,),
            allocations=(make_allocation(),),
        )


def test_round_rejects_delay_end_before_start() -> None:
    state = JobRuntimeState(
        job_id="job-1",
        status="running",
        last_transition_time_s=50.0,
        transition_end_time_s=49.0,
    )

    with pytest.raises(
        ValidationError,
        match="before its transition start",
    ):
        make_round(
            states=(state,),
            allocations=(make_allocation(),),
        )


def test_runtime_state_rejects_negative_transition_end() -> None:
    with pytest.raises(ValidationError):
        JobRuntimeState(
            job_id="job-1",
            status="running",
            last_transition_time_s=0.0,
            transition_end_time_s=-1.0,
        )
