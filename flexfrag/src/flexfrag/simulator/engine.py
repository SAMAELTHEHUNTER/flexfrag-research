from __future__ import annotations

from collections.abc import Iterable

from flexfrag.simulator.admission import apply_job_submission
from flexfrag.simulator.clock import SimulationClock
from flexfrag.simulator.event_queue import EventQueue
from flexfrag.simulator.events import (
    JobSubmissionEvent,
    SimulationEvent,
)
from flexfrag.simulator.state import SimulationState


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
    ) -> None:
        self._state = initial_state
        self._clock = SimulationClock(initial_state.timestamp_s)
        self._event_queue = EventQueue()

        for event in events:
            self.schedule_event(event)

    @property
    def state(self) -> SimulationState:
        return self._state

    @property
    def now_s(self) -> float:
        return self._clock.now_s

    @property
    def has_pending_events(self) -> bool:
        return bool(self._event_queue)

    @property
    def pending_events(self) -> tuple[SimulationEvent, ...]:
        return self._event_queue.snapshot()

    def schedule_event(self, event: SimulationEvent) -> None:
        if event.timestamp_s < self._clock.now_s:
            raise EventSchedulingError(
                f"cannot schedule event {event.event_id!r} "
                "before the current simulation time"
            )
        self._event_queue.push(event)

    def process_next_event_batch(
        self,
    ) -> tuple[SimulationEvent, ...]:
        if not self._event_queue:
            raise IndexError(
                "simulation engine has no pending events"
            )

        ordered_events = self._event_queue.snapshot()
        next_timestamp_s = ordered_events[0].timestamp_s
        ready_events = tuple(
            event
            for event in ordered_events
            if event.timestamp_s == next_timestamp_s
        )

        candidate_state = self._state_at(next_timestamp_s)

        for event in ready_events:
            candidate_state = self._apply_event(
                candidate_state,
                event,
            )

        self._clock.advance_to(next_timestamp_s)

        for expected_event in ready_events:
            popped_event = self._event_queue.pop()
            if popped_event != expected_event:
                raise RuntimeError(
                    "event queue ordering invariant was violated"
                )

        self._state = candidate_state
        return ready_events

    def _state_at(
        self,
        timestamp_s: float,
    ) -> SimulationState:
        return SimulationState(
            timestamp_s=timestamp_s,
            round_index=self._state.round_index,
            cluster=self._state.cluster,
            jobs=self._state.jobs,
            job_states=self._state.job_states,
            active_allocations=self._state.active_allocations,
        )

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
