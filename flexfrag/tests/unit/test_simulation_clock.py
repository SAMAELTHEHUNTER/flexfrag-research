import math

import pytest

from flexfrag.simulator import SimulationClock


def test_clock_starts_at_zero_by_default() -> None:
    clock = SimulationClock()

    assert clock.now_s == 0.0


def test_clock_accepts_explicit_start_time() -> None:
    clock = SimulationClock(start_time_s=12.5)

    assert clock.now_s == 12.5


def test_clock_advances_to_exact_time() -> None:
    clock = SimulationClock(start_time_s=10.0)

    result = clock.advance_to(25.5)

    assert result == 25.5
    assert clock.now_s == 25.5


def test_clock_advances_by_duration() -> None:
    clock = SimulationClock(start_time_s=10.0)

    result = clock.advance_by(7.5)

    assert result == 17.5
    assert clock.now_s == 17.5


def test_clock_allows_zero_duration() -> None:
    clock = SimulationClock(start_time_s=10.0)

    assert clock.advance_by(0.0) == 10.0
    assert clock.advance_to(10.0) == 10.0


def test_clock_rejects_backwards_movement() -> None:
    clock = SimulationClock(start_time_s=10.0)

    with pytest.raises(ValueError, match="cannot move backwards"):
        clock.advance_to(9.0)

    assert clock.now_s == 10.0


def test_clock_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        SimulationClock(start_time_s=-1.0)

    clock = SimulationClock()

    with pytest.raises(ValueError, match="cannot be negative"):
        clock.advance_by(-1.0)


@pytest.mark.parametrize(
    "invalid_value",
    [math.inf, -math.inf, math.nan],
)
def test_clock_rejects_nonfinite_values(
    invalid_value: float,
) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        SimulationClock(start_time_s=invalid_value)

    clock = SimulationClock()

    with pytest.raises(ValueError, match="must be finite"):
        clock.advance_to(invalid_value)


def test_clock_rejects_overflow_from_advance_by() -> None:
    clock = SimulationClock(start_time_s=1e308)

    with pytest.raises(ValueError, match="must be finite"):
        clock.advance_by(1e308)

    assert clock.now_s == 1e308


def test_identical_clock_operations_are_deterministic() -> None:
    first_clock = SimulationClock(start_time_s=5.0)
    second_clock = SimulationClock(start_time_s=5.0)

    first_results = (
        first_clock.advance_by(2.5),
        first_clock.advance_to(20.0),
        first_clock.advance_by(3.0),
    )
    second_results = (
        second_clock.advance_by(2.5),
        second_clock.advance_to(20.0),
        second_clock.advance_by(3.0),
    )

    assert first_results == second_results
    assert first_clock.now_s == second_clock.now_s
