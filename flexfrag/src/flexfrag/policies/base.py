from __future__ import annotations

from typing import Protocol, runtime_checkable

from flexfrag.contracts import SchedulingDecision, SchedulingRound


@runtime_checkable
class SchedulingPolicy(Protocol):
    """Common interface implemented by every FlexFrag scheduling policy."""

    @property
    def name(self) -> str:
        """Return the stable policy identifier."""
        ...

    def schedule(
        self,
        scheduling_round: SchedulingRound,
    ) -> SchedulingDecision:
        """Return one decision for the supplied scheduling round."""
        ...
