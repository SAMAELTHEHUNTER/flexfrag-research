from __future__ import annotations

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from flexfrag.simulator.events import SimulationEvent


class DuplicateEventError(ValueError):
    """Raised when an event identifier already exists in the queue."""


@dataclass(order=True, frozen=True, slots=True)
class _QueueEntry:
    timestamp_s: float
    sequence: int
    event_id: str
    event: SimulationEvent = field(compare=False)


class EventQueue:
    """Deterministic priority queue ordered by simulation time."""

    def __init__(
        self,
        events: Iterable[SimulationEvent] = (),
    ) -> None:
        self._entries: list[_QueueEntry] = []
        self._event_ids: set[str] = set()

        for event in events:
            self.push(event)

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    def push(self, event: SimulationEvent) -> None:
        if event.event_id in self._event_ids:
            raise DuplicateEventError(
                f"duplicate event ID: {event.event_id}"
            )

        entry = _QueueEntry(
            timestamp_s=event.timestamp_s,
            sequence=event.sequence,
            event_id=event.event_id,
            event=event,
        )
        heapq.heappush(self._entries, entry)
        self._event_ids.add(event.event_id)

    def peek(self) -> SimulationEvent:
        if not self._entries:
            raise IndexError("event queue is empty")
        return self._entries[0].event

    def pop(self) -> SimulationEvent:
        if not self._entries:
            raise IndexError("event queue is empty")

        entry = heapq.heappop(self._entries)
        self._event_ids.remove(entry.event_id)
        return entry.event

    def pop_ready(
        self,
        timestamp_s: float,
    ) -> tuple[SimulationEvent, ...]:
        ready_time = float(timestamp_s)

        if not math.isfinite(ready_time):
            raise ValueError("ready timestamp must be finite")
        if ready_time < 0:
            raise ValueError("ready timestamp cannot be negative")

        ready_events: list[SimulationEvent] = []

        while (
            self._entries
            and self._entries[0].timestamp_s <= ready_time
        ):
            ready_events.append(self.pop())

        return tuple(ready_events)

    def snapshot(self) -> tuple[SimulationEvent, ...]:
        return tuple(
            entry.event
            for entry in sorted(self._entries)
        )
