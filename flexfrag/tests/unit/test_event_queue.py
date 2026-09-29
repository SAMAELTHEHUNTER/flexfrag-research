import math

import pytest

from flexfrag.contracts import JobConfiguration, JobSpec
from flexfrag.simulator import (
    DuplicateEventError,
    EventQueue,
    JobSubmissionEvent,
)


def make_event(
    event_id: str,
    *,
    timestamp_s: float,
    sequence: int,
) -> JobSubmissionEvent:
    job = JobSpec(
        job_id=f"job-{event_id}",
        application="training-workload",
        submission_time_s=timestamp_s,
        total_steps=1000,
        configurations=(
            JobConfiguration(
                configuration_id="cpu-1",
                gpu_type=None,
                replicas=1,
                gpu_milli_per_replica=0,
                cpu_millicores_per_replica=1000,
                memory_mib_per_replica=2048,
                global_batch_size=32,
                local_batch_size=32,
                predicted_throughput_steps_per_second=5.0,
                predicted_goodput_samples_per_second=160.0,
            ),
        ),
    )
    return JobSubmissionEvent(
        event_id=event_id,
        timestamp_s=timestamp_s,
        sequence=sequence,
        job=job,
    )


def test_empty_queue() -> None:
    queue = EventQueue()

    assert len(queue) == 0
    assert not queue
    assert queue.snapshot() == ()

    with pytest.raises(IndexError, match="event queue is empty"):
        queue.peek()

    with pytest.raises(IndexError, match="event queue is empty"):
        queue.pop()


def test_queue_orders_events_by_timestamp() -> None:
    later = make_event(
        "later",
        timestamp_s=20.0,
        sequence=0,
    )
    earlier = make_event(
        "earlier",
        timestamp_s=10.0,
        sequence=1,
    )
    queue = EventQueue((later, earlier))

    assert queue.pop() == earlier
    assert queue.pop() == later


def test_sequence_breaks_equal_timestamp_ties() -> None:
    second = make_event(
        "second",
        timestamp_s=10.0,
        sequence=2,
    )
    first = make_event(
        "first",
        timestamp_s=10.0,
        sequence=1,
    )
    queue = EventQueue((second, first))

    assert queue.snapshot() == (first, second)


def test_event_id_breaks_equal_time_and_sequence_ties() -> None:
    event_b = make_event(
        "event-b",
        timestamp_s=10.0,
        sequence=1,
    )
    event_a = make_event(
        "event-a",
        timestamp_s=10.0,
        sequence=1,
    )
    queue = EventQueue((event_b, event_a))

    assert queue.snapshot() == (event_a, event_b)


def test_peek_does_not_remove_event() -> None:
    event = make_event(
        "event-1",
        timestamp_s=10.0,
        sequence=0,
    )
    queue = EventQueue((event,))

    assert queue.peek() == event
    assert queue.peek() == event
    assert len(queue) == 1


def test_duplicate_event_id_is_rejected() -> None:
    original = make_event(
        "event-1",
        timestamp_s=10.0,
        sequence=0,
    )
    duplicate = make_event(
        "event-1",
        timestamp_s=20.0,
        sequence=1,
    )
    queue = EventQueue((original,))

    with pytest.raises(
        DuplicateEventError,
        match="duplicate event ID",
    ):
        queue.push(duplicate)

    assert queue.snapshot() == (original,)


def test_popped_event_id_can_be_reused() -> None:
    event = make_event(
        "event-1",
        timestamp_s=10.0,
        sequence=0,
    )
    queue = EventQueue((event,))

    assert queue.pop() == event
    queue.push(event)

    assert queue.snapshot() == (event,)


def test_pop_ready_is_inclusive_and_leaves_future_events() -> None:
    first = make_event(
        "first",
        timestamp_s=10.0,
        sequence=0,
    )
    second = make_event(
        "second",
        timestamp_s=20.0,
        sequence=1,
    )
    third = make_event(
        "third",
        timestamp_s=30.0,
        sequence=2,
    )
    queue = EventQueue((third, first, second))

    ready = queue.pop_ready(20.0)

    assert ready == (first, second)
    assert queue.snapshot() == (third,)


def test_pop_ready_rejects_negative_timestamp() -> None:
    queue = EventQueue()

    with pytest.raises(
        ValueError,
        match="ready timestamp cannot be negative",
    ):
        queue.pop_ready(-1.0)


@pytest.mark.parametrize(
    "invalid_timestamp",
    [math.inf, -math.inf, math.nan],
)
def test_pop_ready_rejects_nonfinite_timestamp(
    invalid_timestamp: float,
) -> None:
    queue = EventQueue()

    with pytest.raises(
        ValueError,
        match="ready timestamp must be finite",
    ):
        queue.pop_ready(invalid_timestamp)
