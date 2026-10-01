from pathlib import Path

import pytest

from flexfrag.cli.experiment import load_scenario
from flexfrag.contracts import (
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
)
from flexfrag.experiments import ExperimentScenario, run_scenario
from flexfrag.experiments.profiles import (
    ConfigurationObservation,
    calibrate_submitted_job,
)
from flexfrag.metrics import FragmentationDemand
from flexfrag.policies import BoundedCandidatePolicy
from flexfrag.policies.candidates import select_profiled_candidates
from flexfrag.policies.objective import ObjectiveParameters
from flexfrag.simulator import SimulationState

LEVELS = (125, 250, 375, 500, 750, 1000)
GOODPUTS = (4.0, 8.0, 12.0, 20.0, 21.0, 22.0)


def profiled_job() -> JobSpec:
    raw = JobSpec(
        job_id="job",
        application="training",
        submission_time_s=0.0,
        total_steps=100,
        configurations=tuple(
            JobConfiguration(
                configuration_id=f"share-{milli}",
                gpu_type="a100",
                replicas=1,
                gpu_milli_per_replica=milli,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=1024,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=1.0,
                predicted_goodput_samples_per_second=0.0,
            )
            for milli in LEVELS
        ),
    )
    return calibrate_submitted_job(raw, tuple(
        ConfigurationObservation(
            observation_id=f"measured-{milli}",
            source="prior-run",
            job_id="job",
            configuration_id=f"share-{milli}",
            throughput_steps_per_second=1.0,
            goodput_samples_per_second=goodput,
        )
        for milli, goodput in zip(LEVELS, GOODPUTS, strict=True)
    ))


def test_selects_existing_measured_levels_and_current() -> None:
    job = profiled_job()
    selected = select_profiled_candidates(job)
    assert [item.total_gpu_milli for item in selected] == [
        125, 375, 750, 1000,
    ]
    assert selected == tuple(
        item for item in job.configurations if item in selected
    )
    assert [item.total_gpu_milli for item in select_profiled_candidates(
        job, current_configuration_id="share-500"
    )] == [125, 375, 500, 750, 1000]


def test_unprofiled_job_retains_all_supplied_options() -> None:
    job = profiled_job()
    raw_values = job.model_dump()
    for configuration in raw_values["configurations"]:
        configuration["attributes"] = {}
    raw = JobSpec.model_validate(raw_values)
    assert select_profiled_candidates(raw) == raw.configurations


def test_bounded_policy_can_use_profile_guided_candidates() -> None:
    job = profiled_job()
    state = SimulationState(
        cluster=ClusterSpec(
            cluster_id="cluster",
            nodes=(NodeSpec(
                node_id="node",
                cpu_millicores=2000,
                memory_mib=4096,
                gpus=(GPUDeviceSpec(
                    device_id="gpu",
                    gpu_type="a100",
                    memory_mib=40960,
                ),),
            ),),
        ),
        jobs=(job,),
        job_states=(JobRuntimeState(job_id="job", status="pending"),),
    )
    policy = BoundedCandidatePolicy(
        (FragmentationDemand(
            demand_id="future",
            configurations=(job.configurations[0],),
            weight=1.0,
        ),),
        ObjectiveParameters(
            horizon_s=10.0,
            goodput_reference_samples_per_second=22.0,
            fragmentation_reference_gpu_milli=1000.0,
            transition_reference_s=10.0,
            fragmentation_weight=0.0,
            transition_weight=0.0,
        ),
        profile_guided_candidates=True,
    )
    decision = policy.schedule(state.to_scheduling_round())
    assert decision.diagnostics["profile_guided_candidates"] is True
    assert decision.diagnostics["pruned_configurations"] == 2
    assert decision.allocations[0].configuration_id == "share-1000"


def test_scenario_exposes_opt_in_candidate_mode() -> None:
    path = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    values = load_scenario(path).model_dump()
    values["bounded_profile_guided_candidates"] = True
    scenario = ExperimentScenario.model_validate(values)
    result = run_scenario(scenario, "bounded")
    decision = result.history[0].decision
    assert decision is not None
    assert decision.diagnostics["profile_guided_candidates"] is True


def test_profiled_selector_rejects_partial_or_invalid_input() -> None:
    job = profiled_job()
    values = job.model_dump()
    values["configurations"][0]["attributes"] = {}
    partial = JobSpec.model_validate(values)
    with pytest.raises(ValueError, match="every configuration"):
        select_profiled_candidates(partial)
    with pytest.raises(ValueError, match="saturation_fraction"):
        select_profiled_candidates(job, saturation_fraction=float("nan"))
