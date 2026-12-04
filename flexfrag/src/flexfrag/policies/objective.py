from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import Field, model_validator

from flexfrag.contracts import (
    ContractModel,
    SchedulingDecision,
)
from flexfrag.contracts.performance import EvaluationMode
from flexfrag.metrics import (
    FragmentationDemand,
    score_decision_fragmentation,
)
from flexfrag.simulator.completion import next_completion_timestamp
from flexfrag.simulator.progress import advance_progress
from flexfrag.simulator.rates import effective_rates, effective_reward_rate
from flexfrag.simulator.transition import apply_decision

if TYPE_CHECKING:
    from flexfrag.simulator import SimulationState


def _weighted_pair_samples(
    state: SimulationState,
    horizon_s: float,
) -> float:
    """Integrate the active reward over sharing, transitions and completions."""
    end_time_s = state.timestamp_s + horizon_s
    jobs = {job.job_id: job for job in state.jobs}
    samples = 0.0

    while state.timestamp_s < end_time_s:
        transition_ends = (
            job_state.transition_end_time_s
            for job_state in state.job_states
            if job_state.status == "running"
            and job_state.transition_end_time_s is not None
            and job_state.transition_end_time_s > state.timestamp_s
        )
        completion = next_completion_timestamp(state)
        boundaries = [end_time_s, *transition_ends]
        if completion is not None:
            boundaries.append(completion)
        next_time_s = min(boundaries)
        duration_s = next_time_s - state.timestamp_s
        for allocation in state.active_allocations:
            job_state = state.job_state_by_id(allocation.job_id)
            if (
                job_state.transition_end_time_s is not None
                and job_state.transition_end_time_s > state.timestamp_s
            ):
                continue
            throughput, _ = effective_rates(state, allocation.job_id)
            if throughput <= 0:
                continue
            remaining_steps = max(
                0.0, jobs[allocation.job_id].total_steps - job_state.completed_steps
            )
            productive_s = min(duration_s, remaining_steps / throughput)
            samples += (
                jobs[allocation.job_id].fairness_weight
                * effective_reward_rate(state, allocation.job_id)
                * productive_s
            )
        state = advance_progress(state, next_time_s)

    return samples


class ObjectiveParameters(ContractModel):
    """Explicit scales and weights for a small-instance objective."""

    evaluation_mode: EvaluationMode = "learning_goodput"
    fixed_work_reference_samples_per_second: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    horizon_s: float = Field(gt=0, allow_inf_nan=False)
    goodput_reference_samples_per_second: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    fragmentation_reference_gpu_milli: float = Field(
        gt=0,
        allow_inf_nan=False,
    )
    transition_reference_s: float = Field(
        gt=0,
        allow_inf_nan=False,
    )
    fragmentation_weight: float = Field(
        ge=0,
        allow_inf_nan=False,
    )
    transition_weight: float = Field(
        ge=0,
        allow_inf_nan=False,
    )
    pending_wait_weight: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )
    pending_wait_reference_s: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_reward_reference(self) -> ObjectiveParameters:
        if self.evaluation_mode == "fixed_work":
            if self.fixed_work_reference_samples_per_second is None:
                raise ValueError("fixed_work requires its own reference samples/s")
            if self.goodput_reference_samples_per_second is not None:
                raise ValueError("fixed_work must not use a learning-goodput reference")
        elif self.goodput_reference_samples_per_second is None:
            raise ValueError("learning_goodput requires its own reference samples/s")
        elif self.fixed_work_reference_samples_per_second is not None:
            raise ValueError("learning_goodput must not use a fixed-work reference")
        return self

    @property
    def reward_reference_samples_per_second(self) -> float:
        value = (
            self.fixed_work_reference_samples_per_second
            if self.evaluation_mode == "fixed_work"
            else self.goodput_reference_samples_per_second
        )
        assert value is not None
        return value


class DecisionObjectiveScore(ContractModel):
    """Measured components and normalized value for one decision."""

    evaluation_mode: EvaluationMode = "learning_goodput"
    weighted_fixed_work_samples_per_second: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    weighted_goodput_samples_per_second: float | None = Field(
        ge=0,
        allow_inf_nan=False,
    )
    delta_unusable_gpu_milli: float = Field(
        allow_inf_nan=False,
    )
    new_transition_delay_s: float = Field(
        ge=0,
        allow_inf_nan=False,
    )
    served_pending_wait_weighted_s: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )
    value: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_score_mode(self) -> DecisionObjectiveScore:
        if self.evaluation_mode == "fixed_work":
            if (
                self.weighted_fixed_work_samples_per_second is None
                or self.weighted_goodput_samples_per_second is not None
            ):
                raise ValueError("fixed_work score must contain only fixed-work reward")
        elif (
            self.weighted_goodput_samples_per_second is None
            or self.weighted_fixed_work_samples_per_second is not None
        ):
            raise ValueError(
                "learning_goodput score must contain only learning-goodput reward"
            )
        return self

    @property
    def reward_components(self) -> dict[str, float]:
        if self.evaluation_mode == "fixed_work":
            value = self.weighted_fixed_work_samples_per_second
            name = "weighted_fixed_work_samples_per_second"
        else:
            value = self.weighted_goodput_samples_per_second
            name = "weighted_goodput_samples_per_second"
        assert value is not None
        return {name: value}


def score_decision_objective(
    state: SimulationState,
    decision: SchedulingDecision,
    demands: Sequence[FragmentationDemand],
    parameters: ObjectiveParameters,
) -> DecisionObjectiveScore:
    """Score a complete decision using predicted rates over a horizon."""
    if state.evaluation_mode != parameters.evaluation_mode:
        raise ValueError("state and objective evaluation modes must match")
    next_state = apply_decision(state, decision)
    fragmentation = score_decision_fragmentation(
        state,
        decision,
        demands,
    )
    previous_by_job = {
        allocation.job_id: allocation for allocation in state.active_allocations
    }
    previous_states = {job_state.job_id: job_state for job_state in state.job_states}
    jobs_by_id = {job.job_id: job for job in state.jobs}

    weighted_samples = 0.0
    new_transition_delay_s = 0.0
    served_waits: list[float] = []

    for allocation in decision.allocations:
        job = jobs_by_id[allocation.job_id]
        before = previous_states[allocation.job_id]
        after = next_state.job_state_by_id(allocation.job_id)
        previous = previous_by_job.get(allocation.job_id)

        if before.status == "pending":
            since_s = max(
                job.submission_time_s,
                before.last_transition_time_s
                if before.last_transition_time_s is not None
                else job.submission_time_s,
            )
            served_waits.append(
                job.fairness_weight * max(0.0, state.timestamp_s - since_s)
            )

        delay_s = max(
            0.0,
            (after.transition_end_time_s or state.timestamp_s) - state.timestamp_s,
        )
        changed = (
            before.status != "running"
            or previous is None
            or previous.configuration_id != allocation.configuration_id
            or previous.placements != allocation.placements
        )
        if changed:
            new_transition_delay_s += delay_s

        if next_state.gpu_pair_rates:
            continue

        throughput, _ = effective_rates(next_state, allocation.job_id)
        if throughput <= 0:
            continue

        available_s = max(0.0, parameters.horizon_s - delay_s)
        remaining_steps = max(
            0.0,
            float(job.total_steps) - after.completed_steps,
        )
        productive_s = min(
            available_s,
            remaining_steps / throughput,
        )
        weighted_samples += (
            job.fairness_weight
            * effective_reward_rate(next_state, allocation.job_id)
            * productive_s
        )

    if next_state.gpu_pair_rates:
        weighted_samples = _weighted_pair_samples(next_state, parameters.horizon_s)
    weighted_rate = weighted_samples / parameters.horizon_s
    served_pending_wait_weighted_s = math.fsum(served_waits)
    delta_gpu_milli = fragmentation.delta_unusable_gpu_milli
    value = (
        weighted_rate / parameters.reward_reference_samples_per_second
        - parameters.fragmentation_weight
        * delta_gpu_milli
        / parameters.fragmentation_reference_gpu_milli
        - parameters.transition_weight
        * new_transition_delay_s
        / parameters.transition_reference_s
        + parameters.pending_wait_weight
        * served_pending_wait_weighted_s
        / parameters.pending_wait_reference_s
    )

    return DecisionObjectiveScore(
        evaluation_mode=state.evaluation_mode,
        weighted_fixed_work_samples_per_second=(
            weighted_rate if state.evaluation_mode == "fixed_work" else None
        ),
        weighted_goodput_samples_per_second=(
            weighted_rate if state.evaluation_mode == "learning_goodput" else None
        ),
        delta_unusable_gpu_milli=delta_gpu_milli,
        new_transition_delay_s=new_transition_delay_s,
        served_pending_wait_weighted_s=served_pending_wait_weighted_s,
        value=value,
    )
