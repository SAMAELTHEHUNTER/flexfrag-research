"""Bounded Synergy round-progress semantics, separate from scheduling decisions.

Independently implements the equations inspected in the pinned Job component.
One server, finite fixed-duration rounds and nonnegative integral work only.
This module is not installed as a policy or used by the shared simulator engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace


def _finite_positive(value: float, name: str, *, allow_zero: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not allow_zero)
    ):
        raise ValueError(
            f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}"
        )


@dataclass(frozen=True)
class SynergyRoundProgress:
    total_iterations: int
    base_iteration_s: float
    executed_iterations: int = 0
    attained_time_s: float = 0
    speedup: float = 1
    previous_round: tuple[int, float] | None = None

    def __post_init__(self) -> None:
        if type(self.total_iterations) is not int or self.total_iterations <= 0:
            raise ValueError("total_iterations must be a positive integer")
        if type(self.executed_iterations) is not int or not (
            0 <= self.executed_iterations <= self.total_iterations
        ):
            raise ValueError("executed iterations must be integral and within work")
        _finite_positive(self.base_iteration_s, "base_iteration_s")
        _finite_positive(self.speedup, "speedup")
        _finite_positive(self.attained_time_s, "attained_time_s", allow_zero=True)
        if self.previous_round is not None:
            iterations, time = self.previous_round
            if type(iterations) is not int or not (
                0 <= iterations <= self.executed_iterations
            ):
                raise ValueError("invalid rollback iteration checkpoint")
            _finite_positive(time, "checkpoint time", allow_zero=True)
            if time > self.attained_time_s:
                raise ValueError("rollback checkpoint is later than current state")

    def allocate_round(
        self, duration_s: float, *, fair: bool, speedup: float
    ) -> SynergyRoundProgress:
        if type(fair) is not bool:
            raise ValueError("fair must be an explicit bool")
        _finite_positive(duration_s, "round duration", allow_zero=True)
        _finite_positive(speedup, "speedup")
        iteration_s = self.base_iteration_s if fair else self.base_iteration_s / speedup
        _finite_positive(iteration_s, "effective iteration duration")
        ratio = duration_s / iteration_s
        _finite_positive(ratio, "round iteration ratio", allow_zero=True)
        return replace(
            self,
            executed_iterations=min(
                self.total_iterations, self.executed_iterations + math.floor(ratio)
            ),
            attained_time_s=self.attained_time_s + duration_s,
            speedup=speedup,
            previous_round=(self.executed_iterations, self.attained_time_s),
        )

    def rollback_round(self) -> SynergyRoundProgress:
        """Undo the last speculative round once, before a same-round reallocation.

        The wrapper saves a checkpoint instead of accepting arbitrary time
        subtraction. This matches the native fixture's equal-duration rollback
        path; mismatched-duration or arbitrary deployment rollback is unsupported.
        """
        if self.previous_round is None:
            raise ValueError("no active round checkpoint to roll back")
        iterations, time = self.previous_round
        return replace(
            self,
            executed_iterations=iterations,
            attained_time_s=time,
            previous_round=None,
        )

    def release(self) -> SynergyRoundProgress:
        """Release reservations outside this object; keep completed round progress."""
        return replace(self, previous_round=None)

    def snapshot(self, identifier: int) -> dict[str, int | float | bool]:
        remaining_s = self.base_iteration_s * (
            self.total_iterations - self.executed_iterations
        )
        return dict(
            id=identifier,
            iterations=self.executed_iterations,
            attained_time_s=self.attained_time_s,
            speedup=self.speedup,
            finished=self.executed_iterations >= self.total_iterations,
            remaining_fair_s=remaining_s,
            remaining_speedup_s=remaining_s / self.speedup,
        )
