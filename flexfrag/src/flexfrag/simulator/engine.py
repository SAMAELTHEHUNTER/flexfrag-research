from __future__ import annotations

import math
from collections.abc import Iterable
from time import perf_counter

from flexfrag.contracts import SchedulingDecision
from flexfrag.metrics import (
    ClusterSnapshotMetrics,
    SchedulingCallTiming,
    calculate_snapshot_metrics,
)
from flexfrag.policies import SchedulingPolicy
from flexfrag.policies.fairness import pending_since_s
from flexfrag.simulator.admission import apply_job_submission
from flexfrag.simulator.clock import SimulationClock
from flexfrag.simulator.completion import next_completion_timestamp
from flexfrag.simulator.event_queue import EventQueue
from flexfrag.simulator.events import (
    ExperimentEndEvent,
    JobSubmissionEvent,
    SafeIterationEvent,
    SchedulingTickEvent,
    SimulationEvent,
)
from flexfrag.simulator.history import SimulationBoundaryRecord
from flexfrag.simulator.progress import advance_progress
from flexfrag.simulator.state import SimulationState
from flexfrag.simulator.transition import apply_decision


class EventSchedulingError(ValueError):
    """Raised when an event cannot be added to the engine."""


class EventProcessingError(ValueError):
    """Raised when the engine cannot process an event."""


class SimulationEngine:
    """Deterministic event-driven simulation orchestrator."""

    def __init__(
        self,
        initial_state: SimulationState,
        events: Iterable[SimulationEvent] = (),
        policy: SchedulingPolicy | None = None,
        *,
        restart_delay_s: float | None = None,
        migration_delay_s: float | None = None,
        max_pending_wait_s: float | None = None,
    ) -> None:
        for name, delay in (
            ("restart_delay_s", restart_delay_s),
            ("migration_delay_s", migration_delay_s),
        ):
            if delay is not None and (not math.isfinite(delay) or delay < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if (
            restart_delay_s is not None
            and migration_delay_s is not None
            and not math.isfinite(restart_delay_s + migration_delay_s)
        ):
            raise ValueError("combined transition delay must be finite")

        if max_pending_wait_s is not None and (
            not math.isfinite(max_pending_wait_s)
            or max_pending_wait_s <= 0
        ):
            raise ValueError(
                "max_pending_wait_s must be finite and positive"
            )

        self._max_pending_wait_s = max_pending_wait_s
        self._processed_pending_deadlines: set[tuple[str, float]] = set()
        self._restart_delay_s = restart_delay_s
        self._migration_delay_s = migration_delay_s
        self._state = initial_state
        self._initial_snapshot_metrics = calculate_snapshot_metrics(initial_state)
        self._clock = SimulationClock(initial_state.timestamp_s)
        self._event_queue = EventQueue()
        self._policy = policy
        self._last_decision: SchedulingDecision | None = None
        self._history: list[SimulationBoundaryRecord] = []
        self._decision_timings: list[SchedulingCallTiming] = []

        for event in events:
            self.schedule_event(event)

    @property
    def state(self) -> SimulationState:
        return self._state

    @property
    def initial_snapshot_metrics(self) -> ClusterSnapshotMetrics:
        return self._initial_snapshot_metrics

    @property
    def now_s(self) -> float:
        return self._clock.now_s

    @property
    def policy(self) -> SchedulingPolicy | None:
        return self._policy

    @property
    def last_decision(self) -> SchedulingDecision | None:
        return self._last_decision

    @property
    def history(self) -> tuple[SimulationBoundaryRecord, ...]:
        """Return a tuple snapshot of successful boundary records."""
        return tuple(self._history)

    @property
    def decision_timings(self) -> tuple[SchedulingCallTiming, ...]:
        """Return wall time for successfully processed policy calls."""
        return tuple(self._decision_timings)

    @property
    def has_pending_events(self) -> bool:
        return bool(self._event_queue)

    @property
    def has_pending_work(self) -> bool:
        return self.next_boundary_timestamp_s is not None

    @property
    def pending_events(self) -> tuple[SimulationEvent, ...]:
        return self._event_queue.snapshot()

    @property
    def next_boundary_timestamp_s(self) -> float | None:
        candidates: list[float] = []

        if self._event_queue:
            candidates.append(
                self._event_queue.peek().timestamp_s
            )

        completion_timestamp = next_completion_timestamp(
            self._state
        )
        if completion_timestamp is not None:
            candidates.append(completion_timestamp)

        candidates.extend(
            job_state.transition_end_time_s
            for job_state in self._state.job_states
            if job_state.status == "running"
            and job_state.transition_end_time_s is not None
            and job_state.transition_end_time_s > self.now_s
        )

        candidates.extend(
            max(self.now_s, deadline_s)
            for _, _, deadline_s in self._pending_wait_deadlines()
        )

        if not candidates:
            return None

        return min(candidates)

    def _pending_wait_deadlines(
        self,
    ) -> tuple[tuple[str, float, float], ...]:
        if self._max_pending_wait_s is None or self._policy is None:
            return ()

        scheduling_round = self._state.to_scheduling_round()
        deadlines: list[tuple[str, float, float]] = []
        for job_state in scheduling_round.job_states:
            if job_state.status != "pending":
                continue
            since_s = pending_since_s(
                scheduling_round, job_state.job_id
            )
            token = (job_state.job_id, since_s)
            if token in self._processed_pending_deadlines:
                continue
            deadline_s = since_s + self._max_pending_wait_s
            if not math.isfinite(deadline_s):
                raise ValueError("pending wait deadline must be finite")
            deadlines.append((job_state.job_id, since_s, deadline_s))

        return tuple(deadlines)

    def schedule_event(self, event: SimulationEvent) -> None:
        if event.timestamp_s < self._clock.now_s:
            raise EventSchedulingError(
                f"cannot schedule event {event.event_id!r} "
                "before the current simulation time"
            )
        self._event_queue.push(event)

    def process_next_boundary(
        self,
    ) -> tuple[SimulationEvent, ...]:
        next_timestamp_s = self.next_boundary_timestamp_s

        if next_timestamp_s is None:
            raise IndexError(
                "simulation engine has no pending events "
                "or completion boundaries"
            )

        due_pending_deadlines = {
            (job_id, since_s)
            for job_id, since_s, deadline_s
            in self._pending_wait_deadlines()
            if deadline_s <= next_timestamp_s
        }
        ordered_events = self._event_queue.snapshot()
        ready_events = tuple(
            event
            for event in ordered_events
            if event.timestamp_s == next_timestamp_s
        )

        candidate_state = advance_progress(
            self._state,
            next_timestamp_s,
        )

        for event in ready_events:
            candidate_state = self._apply_event(
                candidate_state,
                event,
            )

        boundary_round_id = candidate_state.round_id
        candidate_decision: SchedulingDecision | None = None
        candidate_timing: SchedulingCallTiming | None = None

        if self._policy is not None and not any(
            isinstance(event, ExperimentEndEvent)
            for event in ready_events
        ):
            started_at = perf_counter()
            candidate_decision = self._policy.schedule(
                candidate_state.to_scheduling_round()
            )
            elapsed_s = max(0.0, perf_counter() - started_at)
            candidate_timing = SchedulingCallTiming(
                round_id=boundary_round_id,
                timestamp_s=next_timestamp_s,
                elapsed_s=elapsed_s,
            )
            candidate_state = apply_decision(
                candidate_state,
                candidate_decision,
                restart_delay_s=self._restart_delay_s,
                migration_delay_s=self._migration_delay_s,
            )

        previously_completed_job_ids = {
            job_state.job_id
            for job_state in self._state.job_states
            if job_state.status == "completed"
        }
        boundary_record = SimulationBoundaryRecord(
            boundary_index=len(self._history),
            timestamp_s=next_timestamp_s,
            round_id=boundary_round_id,
            processed_event_ids=tuple(
                event.event_id for event in ready_events
            ),
            submitted_job_ids=tuple(
                event.job.job_id
                for event in ready_events
                if isinstance(event, JobSubmissionEvent)
            ),
            completed_job_ids=tuple(
                sorted(
                    job_state.job_id
                    for job_state in candidate_state.job_states
                    if job_state.status == "completed"
                    and job_state.job_id not in previously_completed_job_ids
                )
            ),
            decision=candidate_decision,
            snapshot_metrics=calculate_snapshot_metrics(candidate_state),
        )

        self._clock.advance_to(next_timestamp_s)

        for expected_event in ready_events:
            popped_event = self._event_queue.pop()
            if popped_event != expected_event:
                raise RuntimeError(
                    "event queue ordering invariant was violated"
                )

        self._state = candidate_state
        self._last_decision = candidate_decision
        self._history.append(boundary_record)
        if candidate_timing is not None:
            self._decision_timings.append(candidate_timing)
        self._processed_pending_deadlines.update(
            due_pending_deadlines
        )
        return ready_events

    def process_next_event_batch(
        self,
    ) -> tuple[SimulationEvent, ...]:
        """Backward-compatible alias for processing one boundary."""

        return self.process_next_boundary()

    @staticmethod
    def _apply_event(
        state: SimulationState,
        event: SimulationEvent,
    ) -> SimulationState:
        if isinstance(event, JobSubmissionEvent):
            return apply_job_submission(state, event)
        if isinstance(event, SafeIterationEvent):
            try:
                job_state = state.job_state_by_id(event.job_id)
            except KeyError as error:
                raise EventProcessingError(str(error)) from error
            if job_state.status != "running":
                raise EventProcessingError("safe iteration requires a running job")
            if (
                job_state.transition_end_time_s is not None
                and job_state.transition_end_time_s > state.timestamp_s
            ):
                raise EventProcessingError("job is still transitioning")
            if not math.isclose(
                job_state.completed_steps,
                event.completed_steps,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise EventProcessingError(
                    "safe iteration step count does not match progress"
                )
            values = state.model_dump()
            for current in values["job_states"]:
                if current["job_id"] == event.job_id:
                    current["safe_iteration_time_s"] = state.timestamp_s
            return SimulationState.model_validate(values)
        if isinstance(event, SchedulingTickEvent | ExperimentEndEvent):
            return state

        raise EventProcessingError(
            f"unsupported simulation event type: "
            f"{type(event).__name__}"
        )
