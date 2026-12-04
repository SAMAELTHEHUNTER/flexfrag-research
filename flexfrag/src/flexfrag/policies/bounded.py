from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from itertools import combinations_with_replacement
from time import perf_counter

from flexfrag.contracts import (
    Allocation,
    JobConfiguration,
    ReplicaPlacement,
    SchedulingDecision,
    SchedulingRound,
)
from flexfrag.contracts.validation import (
    AllocationValidationError,
    validate_active_allocations,
)
from flexfrag.metrics import FragmentationDemand, demands_from_recent_arrivals
from flexfrag.policies.candidates import select_profiled_candidates
from flexfrag.policies.fairness import pending_wait_s
from flexfrag.policies.objective import (
    ObjectiveParameters,
    score_decision_objective,
)
from flexfrag.policies.pareto import pareto_configurations
from flexfrag.simulator.state import SimulationState
from flexfrag.simulator.topology import predicted_placement_rates


class BoundedCandidatePolicy:
    """Limited candidate search for small and medium reference scenarios.

    The limits cap placement probes and objective evaluations. A time
    budget is checked between candidates; exact fragmentation scoring
    cannot be interrupted, so it is not a hard wall-clock guarantee.
    """

    def __init__(
        self,
        demands: Sequence[FragmentationDemand],
        parameters: ObjectiveParameters,
        *,
        max_placement_probes: int = 256,
        max_objective_evaluations: int = 64,
        max_placements_per_configuration: int = 2,
        max_decision_time_s: float | None = None,
        max_pending_wait_s: float | None = None,
        min_residence_s: float = 0.0,
        require_observed_upgrade_gain: bool = False,
        profile_guided_candidates: bool = False,
        saturation_fraction: float = 0.95,
        max_intermediate_levels: int = 1,
        restart_cost_s: float = 0.0,
        migration_cost_s: float = 0.0,
        recent_demand_window_s: float | None = None,
    ) -> None:
        if not demands:
            raise ValueError("fragmentation demands cannot be empty")
        for name, limit in (
            ("max_placement_probes", max_placement_probes),
            ("max_objective_evaluations", max_objective_evaluations),
            (
                "max_placements_per_configuration",
                max_placements_per_configuration,
            ),
        ):
            if type(limit) is not int or limit < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, cost in (
            ("restart_cost_s", restart_cost_s),
            ("migration_cost_s", migration_cost_s),
        ):
            if not math.isfinite(cost) or cost < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if max_decision_time_s is not None and (
            not math.isfinite(max_decision_time_s) or max_decision_time_s <= 0
        ):
            raise ValueError("max_decision_time_s must be finite and positive")
        if max_pending_wait_s is not None and (
            not math.isfinite(max_pending_wait_s) or max_pending_wait_s <= 0
        ):
            raise ValueError("max_pending_wait_s must be finite and positive")
        if not math.isfinite(min_residence_s) or min_residence_s < 0:
            raise ValueError("min_residence_s must be finite and nonnegative")

        self._demands = tuple(demands)
        self._parameters = parameters
        self._max_placement_probes = max_placement_probes
        self._max_objective_evaluations = max_objective_evaluations
        self._max_placements_per_configuration = max_placements_per_configuration
        self._restart_cost_s = restart_cost_s
        self._migration_cost_s = migration_cost_s
        self._max_decision_time_s = max_decision_time_s
        self._max_pending_wait_s = max_pending_wait_s
        self._min_residence_s = min_residence_s
        self._require_observed_upgrade_gain = require_observed_upgrade_gain
        if not math.isfinite(saturation_fraction) or not 0 < saturation_fraction <= 1:
            raise ValueError("saturation_fraction must be finite in (0, 1]")
        if type(max_intermediate_levels) is not int or max_intermediate_levels < 0:
            raise ValueError("max_intermediate_levels must be nonnegative")
        self._profile_guided_candidates = profile_guided_candidates
        self._saturation_fraction = saturation_fraction
        self._max_intermediate_levels = max_intermediate_levels
        if recent_demand_window_s is not None and (
            not math.isfinite(recent_demand_window_s) or recent_demand_window_s <= 0
        ):
            raise ValueError("recent demand window must be finite and positive")
        self._recent_demand_window_s = recent_demand_window_s

    @property
    def name(self) -> str:
        return "bounded"

    @property
    def max_pending_wait_s(self) -> float | None:
        return self._max_pending_wait_s

    def schedule(self, scheduling_round: SchedulingRound) -> SchedulingDecision:
        start_s = perf_counter()
        demands = (
            demands_from_recent_arrivals(
                scheduling_round,
                self._demands,
                window_s=self._recent_demand_window_s,
            )
            if self._recent_demand_window_s is not None
            else self._demands
        )

        def time_expired() -> bool:
            return (
                self._max_decision_time_s is not None
                and perf_counter() - start_s >= self._max_decision_time_s
            )

        jobs_by_id = {job.job_id: job for job in scheduling_round.jobs}
        current_configuration_ids = {
            allocation.job_id: allocation.configuration_id
            for allocation in scheduling_round.active_allocations
        }
        configurations_by_job = {
            job.job_id: (
                select_profiled_candidates(
                    job,
                    evaluation_mode=scheduling_round.evaluation_mode,
                    current_configuration_id=current_configuration_ids.get(job.job_id),
                    saturation_fraction=self._saturation_fraction,
                    max_intermediate_levels=self._max_intermediate_levels,
                )
                if self._profile_guided_candidates
                else pareto_configurations(
                    job.configurations,
                    evaluation_mode=scheduling_round.evaluation_mode,
                    current_configuration_id=current_configuration_ids.get(job.job_id),
                )
            )
            for job in scheduling_round.jobs
        }
        pruned_configurations = sum(
            len(job.configurations) - len(configurations_by_job[job.job_id])
            for job in scheduling_round.jobs
        )
        status_by_id = {
            state.job_id: state.status for state in scheduling_round.job_states
        }
        states_by_id = {state.job_id: state for state in scheduling_round.job_states}

        def can_reconfigure(job_id: str) -> bool:
            current = states_by_id[job_id]
            if (
                jobs_by_id[job_id].preserve_effective_batch
                and current.safe_iteration_time_s != scheduling_round.timestamp_s
            ):
                return False
            if (
                current.transition_end_time_s is not None
                and current.transition_end_time_s > scheduling_round.timestamp_s
            ):
                return False
            return (
                current.last_transition_time_s is None
                or scheduling_round.timestamp_s - current.last_transition_time_s
                >= self._min_residence_s
            )

        pending = sorted(
            (
                job
                for job in scheduling_round.jobs
                if status_by_id[job.job_id] == "pending"
            ),
            key=lambda job: (job.submission_time_s, job.job_id),
        )
        overdue_waits = {
            job.job_id: wait
            for job in pending
            if self._max_pending_wait_s is not None
            for wait in (pending_wait_s(scheduling_round, job.job_id),)
            if wait >= self._max_pending_wait_s
        }
        score_state = SimulationState(
            timestamp_s=scheduling_round.timestamp_s,
            evaluation_mode=scheduling_round.evaluation_mode,
            cluster=scheduling_round.cluster,
            jobs=scheduling_round.jobs,
            job_states=scheduling_round.job_states,
            active_allocations=scheduling_round.active_allocations,
            gpu_pair_rates=scheduling_round.gpu_pair_rates,
        )
        allocations = tuple(scheduling_round.active_allocations)
        known_allocation_ids = {item.allocation_id for item in allocations}
        originally_running = {item.job_id for item in allocations}
        allocation_number = 0
        probes = 0
        evaluations = 0
        uncertain_upgrades_rejected = 0

        def supported_upgrade(previous: Allocation, replacement: Allocation) -> bool:
            """Use observed ranges only for solo configuration upgrades."""
            if (
                not self._require_observed_upgrade_gain
                or previous.configuration_id == replacement.configuration_id
            ):
                return True
            job = jobs_by_id[previous.job_id]
            old = job.configuration_by_id(previous.configuration_id).attributes
            new = job.configuration_by_id(replacement.configuration_id).attributes
            for attributes in (old, new):
                count = attributes.get("profile_observation_count")
                if not isinstance(count, int) or isinstance(count, bool) or count < 2:
                    return False
            prefix = (
                "profile_throughput"
                if scheduling_round.evaluation_mode == "fixed_work"
                else "profile_goodput"
            )
            suffix = (
                "steps_per_second"
                if scheduling_round.evaluation_mode == "fixed_work"
                else "samples_per_second"
            )
            upper = old.get(f"{prefix}_max_{suffix}")
            lower = new.get(f"{prefix}_min_{suffix}")
            if (
                not isinstance(upper, int | float)
                or isinstance(upper, bool)
                or not isinstance(lower, int | float)
                or isinstance(lower, bool)
            ):
                return False
            return math.isfinite(upper) and math.isfinite(lower) and lower > upper

        def decision_for(
            selected: tuple[Allocation, ...],
            number: int,
        ) -> SchedulingDecision:
            allocated = {item.job_id for item in selected}
            return SchedulingDecision(
                decision_id=f"bounded-{scheduling_round.round_id}-{number}",
                round_id=scheduling_round.round_id,
                timestamp_s=scheduling_round.timestamp_s,
                allocations=tuple(sorted(selected, key=lambda item: item.job_id)),
                pending_job_ids=tuple(
                    job.job_id for job in pending if job.job_id not in allocated
                ),
                preempt_job_ids=tuple(sorted(originally_running - allocated)),
            )

        def fairness_key(selected: tuple[Allocation, ...]) -> tuple[int, float, int]:
            allocated = {item.job_id for item in selected}
            served = allocated & overdue_waits.keys()
            return (
                len(served),
                math.fsum(overdue_waits[job_id] for job_id in served),
                len(allocated & originally_running),
            )

        def score(selected: tuple[Allocation, ...]) -> float:
            nonlocal evaluations
            evaluations += 1
            decision = decision_for(selected, evaluations)
            scoring_decision = SchedulingDecision.model_validate(
                {**decision.model_dump(), "round_id": score_state.round_id}
            )
            return score_decision_objective(
                score_state, scoring_decision, demands, self._parameters
            ).value

        def candidate_allocations(
            job_id: str,
            base: tuple[Allocation, ...],
        ) -> Iterator[Allocation]:
            nonlocal allocation_number, probes
            for configuration in configurations_by_job[job_id]:
                targets: list[tuple[str, str | None]] = []
                for node in scheduling_round.cluster.nodes:
                    if configuration.gpu_milli_per_replica == 0:
                        targets.append((node.node_id, None))
                    else:
                        targets.extend(
                            (node.node_id, gpu.device_id)
                            for gpu in node.gpus
                            if gpu.gpu_type == configuration.gpu_type
                        )
                found = 0
                for chosen in combinations_with_replacement(
                    targets, configuration.replicas
                ):
                    if probes >= self._max_placement_probes or time_expired():
                        return
                    probes += 1
                    allocation_number += 1
                    candidate_id = (
                        f"bounded-allocation-{scheduling_round.round_id}-"
                        f"{allocation_number}"
                    )
                    while candidate_id in known_allocation_ids:
                        candidate_id += "-"
                    candidate = self._make_allocation(
                        scheduling_round,
                        job_id,
                        configuration,
                        chosen,
                        candidate_id,
                    )
                    try:
                        validate_active_allocations(
                            (*base, candidate),
                            jobs_by_id,
                            scheduling_round.cluster,
                        )
                    except AllocationValidationError:
                        continue
                    yield candidate
                    found += 1
                    if found >= self._max_placements_per_configuration:
                        break

        best_value = score(allocations)
        best_rank = fairness_key(allocations)
        for job in pending:
            if (
                evaluations >= self._max_objective_evaluations
                or probes >= self._max_placement_probes
                or time_expired()
            ):
                break
            best_allocations = allocations
            best_job_value = best_value
            best_job_rank = best_rank

            for candidate in candidate_allocations(job.job_id, allocations):
                if evaluations >= self._max_objective_evaluations or time_expired():
                    break
                selected = (*allocations, candidate)
                value = score(selected)
                rank = fairness_key(selected)
                if (rank, value) > (best_job_rank, best_job_value):
                    best_job_value = value
                    best_job_rank = rank
                    best_allocations = selected

            # Explore one running job's reconfiguration along with admission.
            # Other allocations remain reserved throughout the search.
            for previous in allocations:
                if (
                    evaluations >= self._max_objective_evaluations
                    or probes >= self._max_placement_probes
                    or time_expired()
                ):
                    break
                if previous.job_id not in originally_running:
                    continue
                if not can_reconfigure(previous.job_id):
                    continue
                remaining = tuple(
                    item for item in allocations if item.job_id != previous.job_id
                )
                for replacement in candidate_allocations(previous.job_id, remaining):
                    if (
                        evaluations >= self._max_objective_evaluations
                        or probes >= self._max_placement_probes
                        or time_expired()
                    ):
                        break
                    if (
                        replacement.configuration_id == previous.configuration_id
                        and replacement.placements == previous.placements
                    ):
                        continue
                    for candidate in candidate_allocations(
                        job.job_id, (*remaining, replacement)
                    ):
                        if (
                            evaluations >= self._max_objective_evaluations
                            or time_expired()
                        ):
                            break
                        selected = (*remaining, replacement, candidate)
                        value = score(selected)
                        rank = fairness_key(selected)
                        if (rank, value) > (best_job_rank, best_job_value):
                            best_job_value = value
                            best_job_rank = rank
                            best_allocations = selected

            # An overdue job may require freeing a running allocation.
            if job.job_id in overdue_waits:
                for previous in allocations:
                    if (
                        previous.job_id not in originally_running
                        or (
                            jobs_by_id[previous.job_id].preserve_effective_batch
                            and states_by_id[previous.job_id].safe_iteration_time_s
                            != scheduling_round.timestamp_s
                        )
                        or evaluations >= self._max_objective_evaluations
                        or probes >= self._max_placement_probes
                        or time_expired()
                    ):
                        continue
                    remaining = tuple(
                        item for item in allocations if item.job_id != previous.job_id
                    )
                    for candidate in candidate_allocations(job.job_id, remaining):
                        if (
                            evaluations >= self._max_objective_evaluations
                            or time_expired()
                        ):
                            break
                        selected = (*remaining, candidate)
                        value = score(selected)
                        rank = fairness_key(selected)
                        if (rank, value) > (best_job_rank, best_job_value):
                            best_job_value = value
                            best_job_rank = rank
                            best_allocations = selected

            allocations = best_allocations
            best_value = best_job_value
            best_rank = best_job_rank

        # Revisit a running job after another job completes and releases
        # resources. Keep all other allocations reserved.
        for previous in tuple(allocations):
            if (
                evaluations >= self._max_objective_evaluations
                or probes >= self._max_placement_probes
                or time_expired()
            ):
                break
            if not can_reconfigure(previous.job_id):
                continue
            remaining = tuple(
                item for item in allocations if item.job_id != previous.job_id
            )
            for replacement in candidate_allocations(previous.job_id, remaining):
                if evaluations >= self._max_objective_evaluations or time_expired():
                    break
                if (
                    replacement.configuration_id == previous.configuration_id
                    and replacement.placements == previous.placements
                ):
                    continue
                if not supported_upgrade(previous, replacement):
                    uncertain_upgrades_rejected += 1
                    continue
                selected = (*remaining, replacement)
                value = score(selected)
                rank = fairness_key(selected)
                if (rank, value) > (best_rank, best_value):
                    best_value = value
                    best_rank = rank
                    allocations = selected

        decision = decision_for(allocations, evaluations)
        return SchedulingDecision.model_validate(
            {
                **decision.model_dump(),
                "objective_components": {"value": best_value},
                "diagnostics": {
                    "policy": self.name,
                    "placement_probes": probes,
                    "objective_evaluations": evaluations,
                    "pruned_configurations": pruned_configurations,
                    "profile_guided_candidates": self._profile_guided_candidates,
                    "time_budget_exhausted": time_expired(),
                    "overdue_jobs": len(overdue_waits),
                    "served_overdue_jobs": best_rank[0],
                    "uncertain_upgrades_rejected": uncertain_upgrades_rejected,
                    "demand_count": len(demands),
                },
            }
        )

    def _make_allocation(
        self,
        scheduling_round: SchedulingRound,
        job_id: str,
        configuration: JobConfiguration,
        targets: tuple[tuple[str, str | None], ...],
        allocation_id: str,
    ) -> Allocation:
        placements = tuple(
            ReplicaPlacement(
                replica_index=index,
                node_id=node_id,
                gpu_device_id=device_id,
                cpu_millicores=configuration.cpu_millicores_per_replica,
                memory_mib=configuration.memory_mib_per_replica,
                gpu_milli=configuration.gpu_milli_per_replica,
            )
            for index, (node_id, device_id) in enumerate(targets)
        )
        throughput, goodput = predicted_placement_rates(
            scheduling_round.cluster, configuration, placements
        )
        return Allocation(
            allocation_id=allocation_id,
            job_id=job_id,
            configuration_id=configuration.configuration_id,
            timestamp_s=scheduling_round.timestamp_s,
            placements=placements,
            expected_throughput_steps_per_second=throughput,
            expected_goodput_samples_per_second=goodput,
            restart_cost_s=self._restart_cost_s,
            migration_cost_s=self._migration_cost_s,
        )
