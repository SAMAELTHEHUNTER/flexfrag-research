from __future__ import annotations

import math
from collections.abc import Iterable

from flexfrag.contracts import SchedulingDecision
from flexfrag.metrics import (
    ClusterSnapshotMetrics,
    calculate_snapshot_metrics,
)
from flexfrag.policies import SchedulingPolicy
from flexfrag.simulator.admission import apply_job_submission
from flexfrag.simulator.clock import SimulationClock
from flexfrag.simulator.completion import next_completion_timestamp
from flexfrag.simulator.event_queue import EventQueue
from flexfrag.simulator.events import (
    JobSubmissionEvent,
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

        self._restart_delay_s = restart_delay_s
        self._migration_delay_s = migration_delay_s
        self._state = initial_state
        self._initial_snapshot_metrics = calculate_snapshot_metrics(initial_state)
        self._clock = SimulationClock(initial_state.timestamp_s)
        self._event_queue = EventQueue()
        self._policy = policy
        self._last_decision: SchedulingDecision | None = None
        self._history: list[SimulationBoundaryRecord] = []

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
    def has_pending_events(self) -> bool:
        return bool(self._event_queue)

    @property
    def has_pending_work(self) -> bool:
        return (
            bool(self._event_queue)
            or next_completion_timestamp(self._state)
            is not None
            or any(
                job_state.status == "running"
                and job_state.transition_end_time_s is not None
                and job_state.transition_end_time_s > self.now_s
                for job_state in self._state.job_states
            )
        )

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

        if not candidates:
            return None

        return min(candidates)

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

        if self._policy is not None:
            candidate_decision = self._policy.schedule(
                candidate_state.to_scheduling_round()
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

        raise EventProcessingError(
            f"unsupported simulation event type: "
            f"{type(event).__name__}"
        )
