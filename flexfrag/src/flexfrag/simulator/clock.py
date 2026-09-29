from __future__ import annotations

import math


class SimulationClock:
    """Monotonic deterministic clock measured in simulation seconds."""

    def __init__(self, start_time_s: float = 0.0) -> None:
        self._now_s = self._validate_time(
            start_time_s,
            field_name="start time",
        )

    @property
    def now_s(self) -> float:
        return self._now_s

    def advance_to(self, timestamp_s: float) -> float:
        validated_time = self._validate_time(
            timestamp_s,
            field_name="target time",
        )
        if validated_time < self._now_s:
            raise ValueError(
                "simulation clock cannot move backwards"
            )

        self._now_s = validated_time
        return self._now_s

    def advance_by(self, duration_s: float) -> float:
        validated_duration = self._validate_time(
            duration_s,
            field_name="duration",
        )
        return self.advance_to(self._now_s + validated_duration)

    @staticmethod
    def _validate_time(
        value: float,
        *,
        field_name: str,
    ) -> float:
        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError(f"{field_name} must be finite")
        if numeric_value < 0:
            raise ValueError(f"{field_name} cannot be negative")

        return numeric_value
