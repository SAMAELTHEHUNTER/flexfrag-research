from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from flexfrag.contracts import ContractModel
from flexfrag.experiments.profiles import (
    ConfigurationObservation,
    calibrate_submitted_job,
)
from flexfrag.experiments.runner import ExperimentResult, run_experiment
from flexfrag.metrics import FragmentationDemand
from flexfrag.policies import (
    BestFitPolicy,
    BoundedCandidatePolicy,
    FIFOPolicy,
    NoOpPolicy,
    ReferencePolicy,
    SchedulingPolicy,
    SmallMilpPolicy,
)
from flexfrag.policies.objective import ObjectiveParameters
from flexfrag.simulator import JobSubmissionEvent, SimulationState


class ExperimentScenario(ContractModel):
    """Validated inputs shared by policies in one comparison."""

    scenario_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
    initial_state: SimulationState
    submissions: tuple[JobSubmissionEvent, ...] = ()
    profiles: tuple[ConfigurationObservation, ...] = ()
    demands: Annotated[
        tuple[FragmentationDemand, ...],
        Field(min_length=1),
    ]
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
    bounded_max_decision_time_s: float = Field(
        default=1.0, gt=0, allow_inf_nan=False
    )
    bounded_min_residence_s: float = Field(
        default=0.0, ge=0, allow_inf_nan=False
    )
    bounded_require_observed_upgrade_gain: bool = False
    milp_max_decisions: int = Field(default=1000, ge=1)
    milp_max_simultaneous_migrations: int | None = Field(
        default=None, ge=0
    )

    @model_validator(mode="after")
    def validate_timeline(self) -> ExperimentScenario:
        if self.horizon_s <= self.initial_state.timestamp_s:
            raise ValueError("horizon must be later than initial time")
        if any(
            event.timestamp_s < self.initial_state.timestamp_s
            or event.timestamp_s > self.horizon_s
            for event in self.submissions
        ):
            raise ValueError("submissions must fall within the horizon")
        submission_jobs = {
            event.job.job_id: event.job for event in self.submissions
        }
        if len(submission_jobs) != len(self.submissions):
            raise ValueError("submission job IDs must be unique")
        observation_ids = [item.observation_id for item in self.profiles]
        if len(observation_ids) != len(set(observation_ids)):
            raise ValueError("profile observation IDs must be unique")
        by_job: dict[str, list[ConfigurationObservation]] = {}
        for observation in self.profiles:
            if observation.job_id not in submission_jobs:
                raise ValueError(
                    "profile observations must reference submitted jobs"
                )
            by_job.setdefault(observation.job_id, []).append(observation)
        for job_id, observations in by_job.items():
            calibrate_submitted_job(submission_jobs[job_id], observations)
        return self


def run_scenario(
    scenario: ExperimentScenario,
    policy_name: Literal[
        "reference", "bounded", "milp", "fifo", "best_fit", "noop"
    ],
) -> ExperimentResult:
    """Run one policy against the scenario's common workload."""

    if policy_name == "reference":
        policy: SchedulingPolicy = ReferencePolicy(
            scenario.demands,
            scenario.objective_parameters,
            max_pending_wait_s=scenario.max_pending_wait_s,
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
        )
    elif policy_name == "bounded":
        policy = BoundedCandidatePolicy(
            scenario.demands,
            scenario.objective_parameters,
            max_placement_probes=scenario.bounded_max_placement_probes,
            max_objective_evaluations=(
                scenario.bounded_max_objective_evaluations
            ),
            max_placements_per_configuration=(
                scenario.bounded_max_placements_per_configuration
            ),
            max_decision_time_s=scenario.bounded_max_decision_time_s,
            max_pending_wait_s=scenario.max_pending_wait_s,
            min_residence_s=scenario.bounded_min_residence_s,
            require_observed_upgrade_gain=(
                scenario.bounded_require_observed_upgrade_gain
            ),
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
        )
    elif policy_name == "milp":
        policy = SmallMilpPolicy(
            scenario.demands,
            scenario.objective_parameters,
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
            max_decisions=scenario.milp_max_decisions,
            max_simultaneous_migrations=(
                scenario.milp_max_simultaneous_migrations
            ),
        )
    elif policy_name == "best_fit":
        policy = BestFitPolicy(
            restart_cost_s=scenario.restart_cost_s,
            migration_cost_s=scenario.migration_cost_s,
        )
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
    submissions = tuple(
        JobSubmissionEvent.model_validate(
            {
                **event.model_dump(),
                "job": calibrate_submitted_job(
                    event.job, profiles_by_job.get(event.job.job_id, ())
                ),
            }
        )
        for event in scenario.submissions
    )

    return run_experiment(
        scenario.initial_state,
        submissions,
        policy,
        scenario.demands,
        horizon_s=scenario.horizon_s,
        max_boundaries=scenario.max_boundaries,
    )
