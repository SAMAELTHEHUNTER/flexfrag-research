from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel, Identifier, JobSpec
from flexfrag.contracts.cluster import rack_group_key
from flexfrag.contracts.performance import validate_job_mode
from flexfrag.experiments.fixed_work_profiles import (
    FixedWorkObservation,
    calibrate_fixed_work_job,
)
from flexfrag.experiments.interference import (
    GPUPairObservation,
    summarize_gpu_pair_observations,
)
from flexfrag.experiments.profiles import (
    ConfigurationObservation,
    DistributedStepObservation,
    RackSpanObservation,
    calibrate_distributed_step_timings,
    calibrate_rack_span_rates,
    calibrate_submitted_job,
)
from flexfrag.experiments.runner import ExperimentResult, run_experiment
from flexfrag.metrics import FragmentationDemand, demands_from_history
from flexfrag.policies import (
    BestFitPolicy,
    BoundedCandidatePolicy,
    FGDFIFOAdapterPolicy,
    FIFOPolicy,
    NoOpPolicy,
    ReferencePolicy,
    SchedulingPolicy,
    SmallMilpPolicy,
)
from flexfrag.policies.objective import ObjectiveParameters
from flexfrag.policies.sia_rigid import (
    SiaRigidAdapterPolicy,
    SiaRigidAdapterSettings,
    validate_sia_rigid_catalog,
)
from flexfrag.policies.synergy_tune import (
    SynergyAdapterSettings,
    SynergyTuneAdapterPolicy,
    validate_synergy_catalog,
)
from flexfrag.simulator import JobSubmissionEvent, SimulationState


class ExperimentScenario(ContractModel):
    """Validated inputs shared by policies in one comparison."""

    scenario_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    initial_state: SimulationState
    synergy_adapter_settings: SynergyAdapterSettings | None = None
    sia_rigid_adapter_settings: SiaRigidAdapterSettings | None = None
    submissions: tuple[JobSubmissionEvent, ...] = ()
    profiles: tuple[ConfigurationObservation, ...] = ()
    fixed_work_profiles: tuple[FixedWorkObservation, ...] = ()
    rack_span_observations: tuple[RackSpanObservation, ...] = ()
    distributed_step_observations: tuple[DistributedStepObservation, ...] = ()
    gpu_pair_observations: tuple[GPUPairObservation, ...] = ()
    demands: tuple[FragmentationDemand, ...] = ()
    historical_demand_jobs: tuple[JobSpec, ...] = ()
    historical_demand_source: Identifier | None = None
    recent_demand_window_s: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    horizon_s: float = Field(gt=0, allow_inf_nan=False)
    objective_parameters: ObjectiveParameters
    max_pending_wait_s: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    restart_cost_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )
    migration_cost_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )
    max_boundaries: int = Field(default=10_000, ge=2)
    bounded_max_placement_probes: int = Field(default=256, ge=1)
    bounded_max_objective_evaluations: int = Field(default=64, ge=1)
    bounded_max_placements_per_configuration: int = Field(default=2, ge=1)
    bounded_max_decision_time_s: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    bounded_min_residence_s: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    bounded_require_observed_upgrade_gain: bool = False
    bounded_profile_guided_candidates: bool = False
    bounded_saturation_fraction: float = Field(
        default=0.95, gt=0, le=1, allow_inf_nan=False
    )
    bounded_max_intermediate_levels: int = Field(default=1, ge=0)
    milp_max_decisions: int = Field(default=1000, ge=1)
    milp_max_simultaneous_migrations: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_timeline(self) -> ExperimentScenario:
        mode = self.initial_state.evaluation_mode
        if self.sia_rigid_adapter_settings is not None:
            if mode != "fixed_work":
                raise ValueError("Sia rigid settings require fixed_work")
            validate_sia_rigid_catalog(
                self.sia_rigid_adapter_settings,
                self.initial_state.cluster,
                (*self.initial_state.jobs, *(e.job for e in self.submissions)),
            )
        if self.synergy_adapter_settings is not None:
            if mode != "fixed_work":
                raise ValueError("Synergy settings require fixed_work mode")
            validate_synergy_catalog(
                self.synergy_adapter_settings,
                self.initial_state.cluster,
                (*self.initial_state.jobs, *(event.job for event in self.submissions)),
            )
        if mode != self.objective_parameters.evaluation_mode:
            raise ValueError("scenario state and objective evaluation modes must match")
        for event in self.submissions:
            validate_job_mode(event.job, mode)
        if mode == "fixed_work" and (
            self.profiles
            or self.rack_span_observations
            or self.distributed_step_observations
        ):
            raise ValueError("fixed_work uses dedicated throughput-only profiles")
        if mode != "fixed_work" and self.fixed_work_profiles:
            raise ValueError("throughput-only profiles require fixed_work mode")
        ids = [item.observation_id for item in self.fixed_work_profiles]
        if len(ids) != len(set(ids)):
            raise ValueError("fixed-work observation IDs must be unique")
        fixed_jobs = {event.job.job_id: event.job for event in self.submissions}
        fixed_groups: dict[str, list[FixedWorkObservation]] = {}
        for fixed_observation in self.fixed_work_profiles:
            if fixed_observation.job_id not in fixed_jobs:
                raise ValueError("fixed-work profiles must reference submitted jobs")
            fixed_groups.setdefault(fixed_observation.job_id, []).append(
                fixed_observation
            )
        for fixed_job_id, fixed_items in fixed_groups.items():
            calibrate_fixed_work_job(fixed_jobs[fixed_job_id], fixed_items)
        if bool(self.demands) == bool(self.historical_demand_jobs):
            raise ValueError(
                "provide either explicit demands or historical demand jobs"
            )
        if bool(self.historical_demand_jobs) != bool(self.historical_demand_source):
            raise ValueError("historical demand jobs require a source")
        if self.historical_demand_jobs:
            demands_from_history(self.historical_demand_jobs)
            evaluation_ids = {job.job_id for job in self.initial_state.jobs} | {
                event.job.job_id for event in self.submissions
            }
            if evaluation_ids & {job.job_id for job in self.historical_demand_jobs}:
                raise ValueError(
                    "historical demand jobs must be separate from evaluation jobs"
                )
        if self.horizon_s <= self.initial_state.timestamp_s:
            raise ValueError("horizon must be later than initial time")
        if any(
            event.timestamp_s < self.initial_state.timestamp_s
            or event.timestamp_s > self.horizon_s
            for event in self.submissions
        ):
            raise ValueError("submissions must fall within the horizon")
        submission_jobs = {event.job.job_id: event.job for event in self.submissions}
        if len(submission_jobs) != len(self.submissions):
            raise ValueError("submission job IDs must be unique")
        observation_ids = [item.observation_id for item in self.profiles]
        if len(observation_ids) != len(set(observation_ids)):
            raise ValueError("profile observation IDs must be unique")
        by_job: dict[str, list[ConfigurationObservation]] = {}
        for observation in self.profiles:
            if observation.job_id not in submission_jobs:
                raise ValueError("profile observations must reference submitted jobs")
            by_job.setdefault(observation.job_id, []).append(observation)
        for job_id, observations in by_job.items():
            calibrate_submitted_job(submission_jobs[job_id], observations)

        span_ids = [item.observation_id for item in self.rack_span_observations]
        if len(span_ids) != len(set(span_ids)) or set(span_ids) & set(observation_ids):
            raise ValueError("rack-span observation IDs must be unique")
        span_by_job: dict[str, list[RackSpanObservation]] = {}
        for span_observation in self.rack_span_observations:
            if span_observation.job_id not in submission_jobs:
                raise ValueError("rack-span observations must reference submitted jobs")
            if span_observation.distinct_racks > len(
                {rack_group_key(node) for node in self.initial_state.cluster.nodes}
            ):
                raise ValueError("rack-span observation exceeds cluster rack count")
            if span_observation.node_ids:
                configuration = submission_jobs[
                    span_observation.job_id
                ].configuration_by_id(span_observation.configuration_id)
                if len(span_observation.node_ids) != configuration.replicas:
                    raise ValueError(
                        "rack-span observation requires one node per replica"
                    )
                try:
                    observed_racks = {
                        rack_group_key(self.initial_state.cluster.node_by_id(node_id))
                        for node_id in span_observation.node_ids
                    }
                except KeyError as error:
                    raise ValueError(
                        "rack-span observation references an unknown node"
                    ) from error
                if len(observed_racks) != span_observation.distinct_racks:
                    raise ValueError(
                        "rack-span observation node IDs disagree with rack count"
                    )
            span_by_job.setdefault(span_observation.job_id, []).append(span_observation)
        for job_id, items in span_by_job.items():
            calibrate_rack_span_rates(submission_jobs[job_id], items)

        timing_ids = [
            timing.observation_id for timing in self.distributed_step_observations
        ]
        if len(timing_ids) != len(set(timing_ids)) or set(timing_ids) & (
            set(observation_ids) | set(span_ids)
        ):
            raise ValueError("distributed timing observation IDs must be unique")
        timing_by_job: dict[str, list[DistributedStepObservation]] = {}
        for timing in self.distributed_step_observations:
            if timing.job_id not in submission_jobs:
                raise ValueError("distributed timings must reference submitted jobs")
            timing_by_job.setdefault(timing.job_id, []).append(timing)
        for job_id, timings in timing_by_job.items():
            calibrate_distributed_step_timings(
                submission_jobs[job_id], self.initial_state.cluster, timings
            )

        pair_ids = [item.observation_id for item in self.gpu_pair_observations]
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("GPU pair observation IDs must be unique")
        if set(pair_ids) & (set(observation_ids) | set(span_ids) | set(timing_ids)):
            raise ValueError("profile and GPU pair observation IDs must differ")
        if self.gpu_pair_observations and self.initial_state.gpu_pair_rates:
            raise ValueError("GPU pair rates have two conflicting sources")
        jobs_by_id = {
            job.job_id: job
            for job in (*self.initial_state.jobs, *submission_jobs.values())
        }
        for item in self.gpu_pair_observations:
            try:
                first = jobs_by_id[item.first_job_id].configuration_by_id(
                    item.first_configuration_id
                )
                second = jobs_by_id[item.second_job_id].configuration_by_id(
                    item.second_configuration_id
                )
            except KeyError as error:
                raise ValueError(
                    "GPU pair observation references an unknown job or configuration"
                ) from error
            if first.gpu_type != item.gpu_type or second.gpu_type != item.gpu_type:
                raise ValueError("GPU pair configuration types must match")
            if first.replicas != 1 or second.replicas != 1:
                raise ValueError("GPU pair observations require single-replica jobs")
            if not any(
                gpu.gpu_type == item.gpu_type
                and gpu.capacity_milli
                >= (first.gpu_milli_per_replica + second.gpu_milli_per_replica)
                and gpu.memory_mib
                >= (
                    first.gpu_memory_mib_per_replica + second.gpu_memory_mib_per_replica
                )
                and node.cpu_millicores
                >= (
                    first.cpu_millicores_per_replica + second.cpu_millicores_per_replica
                )
                and node.memory_mib
                >= (first.memory_mib_per_replica + second.memory_mib_per_replica)
                for node in self.initial_state.cluster.nodes
                for gpu in node.gpus
            ):
                raise ValueError(
                    "GPU pair cannot share a device in the scenario cluster"
                )
        return self

    @property
    def resolved_demands(self) -> tuple[FragmentationDemand, ...]:
        """Return the same demand sample for each compared policy."""
        if self.historical_demand_jobs:
            return demands_from_history(self.historical_demand_jobs)
        return self.demands


def run_scenario(
    scenario: ExperimentScenario,
    policy_name: Literal[
        "reference",
        "bounded",
        "milp",
        "fifo",
        "best_fit",
        "noop",
        "fgd_fifo_adapter",
        "synergy_tune_adapter",
        "sia_rigid_adapter",
    ],
) -> ExperimentResult:
    """Run one policy against the scenario's common workload."""

    demands = scenario.resolved_demands

    if policy_name == "reference":
        policy: SchedulingPolicy = ReferencePolicy(
            demands,
            scenario.objective_parameters,
            max_pending_wait_s=scenario.max_pending_wait_s,
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
            recent_demand_window_s=scenario.recent_demand_window_s,
        )
    elif policy_name == "bounded":
        policy = BoundedCandidatePolicy(
            demands,
            scenario.objective_parameters,
            max_placement_probes=scenario.bounded_max_placement_probes,
            max_objective_evaluations=(scenario.bounded_max_objective_evaluations),
            max_placements_per_configuration=(
                scenario.bounded_max_placements_per_configuration
            ),
            max_decision_time_s=scenario.bounded_max_decision_time_s,
            max_pending_wait_s=scenario.max_pending_wait_s,
            min_residence_s=scenario.bounded_min_residence_s,
            require_observed_upgrade_gain=(
                scenario.bounded_require_observed_upgrade_gain
            ),
            profile_guided_candidates=scenario.bounded_profile_guided_candidates,
            saturation_fraction=scenario.bounded_saturation_fraction,
            max_intermediate_levels=scenario.bounded_max_intermediate_levels,
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
            recent_demand_window_s=scenario.recent_demand_window_s,
        )
    elif policy_name == "milp":
        policy = SmallMilpPolicy(
            demands,
            scenario.objective_parameters,
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
            max_decisions=scenario.milp_max_decisions,
            recent_demand_window_s=scenario.recent_demand_window_s,
            max_simultaneous_migrations=(scenario.milp_max_simultaneous_migrations),
        )
    elif policy_name == "best_fit":
        policy = BestFitPolicy(
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
        )
    elif policy_name == "fgd_fifo_adapter":
        if (
            scenario.restart_cost_s
            or scenario.migration_cost_s
            or scenario.max_pending_wait_s is not None
            or scenario.recent_demand_window_s is not None
        ):
            raise ValueError(
                "FGD adapter rejects transition costs and fairness/history windows"
            )
        policy = FGDFIFOAdapterPolicy(demands)
    elif policy_name == "synergy_tune_adapter":
        if scenario.synergy_adapter_settings is None:
            raise ValueError("Synergy adapter needs explicit scenario settings")
        if (
            scenario.restart_cost_s
            or scenario.migration_cost_s
            or scenario.max_pending_wait_s is not None
            or scenario.recent_demand_window_s is not None
        ):
            raise ValueError(
                "Synergy adapter rejects transition/fairness/history settings"
            )
        policy = SynergyTuneAdapterPolicy(scenario.synergy_adapter_settings)
    elif policy_name == "sia_rigid_adapter":
        if scenario.sia_rigid_adapter_settings is None:
            raise ValueError("Sia rigid adapter needs explicit scenario settings")
        if (
            scenario.restart_cost_s
            or scenario.migration_cost_s
            or scenario.max_pending_wait_s is not None
            or scenario.recent_demand_window_s is not None
        ):
            raise ValueError(
                "Sia rigid adapter rejects transition/fairness/history settings"
            )
        policy = SiaRigidAdapterPolicy(scenario.sia_rigid_adapter_settings)
    elif policy_name == "fifo":
        policy = FIFOPolicy(
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
        )
    elif policy_name == "noop":
        policy = NoOpPolicy()
    else:
        raise ValueError(f"unknown experiment policy: {policy_name}")

    profiles_by_job: dict[str, list[ConfigurationObservation]] = {}
    for observation in scenario.profiles:
        profiles_by_job.setdefault(observation.job_id, []).append(observation)
    spans_by_job: dict[str, list[RackSpanObservation]] = {}
    for span_observation in scenario.rack_span_observations:
        spans_by_job.setdefault(span_observation.job_id, []).append(span_observation)
    timings_by_job: dict[str, list[DistributedStepObservation]] = {}
    for timing in scenario.distributed_step_observations:
        timings_by_job.setdefault(timing.job_id, []).append(timing)
    fixed_groups: dict[str, list[FixedWorkObservation]] = {}
    for fixed_item in scenario.fixed_work_profiles:
        fixed_groups.setdefault(fixed_item.job_id, []).append(fixed_item)
    submissions = tuple(
        JobSubmissionEvent.model_validate(
            {
                **event.model_dump(),
                "job": calibrate_distributed_step_timings(
                    calibrate_rack_span_rates(
                        calibrate_submitted_job(
                            (
                                calibrate_fixed_work_job(
                                    event.job, fixed_groups.get(event.job.job_id, ())
                                )
                                if scenario.initial_state.evaluation_mode
                                == "fixed_work"
                                else event.job
                            ),
                            profiles_by_job.get(event.job.job_id, ()),
                        ),
                        spans_by_job.get(event.job.job_id, ()),
                    ),
                    scenario.initial_state.cluster,
                    timings_by_job.get(event.job.job_id, ()),
                ),
            }
        )
        for event in scenario.submissions
    )

    pair_groups: dict[tuple[str, str, str, str, str], list[GPUPairObservation]] = {}
    for item in scenario.gpu_pair_observations:
        key = (
            item.first_job_id,
            item.first_configuration_id,
            item.second_job_id,
            item.second_configuration_id,
            item.gpu_type,
        )
        pair_groups.setdefault(key, []).append(item)
    initial_state = SimulationState.model_validate(
        {
            **scenario.initial_state.model_dump(),
            "gpu_pair_rates": tuple(
                summarize_gpu_pair_observations(items)
                for _, items in sorted(pair_groups.items())
            )
            if pair_groups
            else scenario.initial_state.gpu_pair_rates,
        }
    )

    return run_experiment(
        initial_state,
        submissions,
        policy,
        demands,
        horizon_s=scenario.horizon_s,
        max_boundaries=scenario.max_boundaries,
    )
