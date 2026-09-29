from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import Field

from flexfrag.contracts import ContractModel, SchedulingDecision
from flexfrag.metrics.fragmentation import (
    FragmentationDemand,
    FragmentationMetrics,
    calculate_fragmentation_metrics,
)

if TYPE_CHECKING:
    from flexfrag.simulator import SimulationState


class DecisionFragmentationDelta(ContractModel):
    """Fragmentation before and after a complete scheduling decision."""

    before: FragmentationMetrics
    after: FragmentationMetrics
    delta_unusable_gpu_milli: float = Field(allow_inf_nan=False)


def score_decision_fragmentation(
    state: SimulationState,
    decision: SchedulingDecision,
    demands: Sequence[FragmentationDemand],
) -> DecisionFragmentationDelta:
    """Apply a validated decision and measure its fragmentation change."""
    from flexfrag.simulator.transition import apply_decision

    next_state = apply_decision(state, decision)
    before = calculate_fragmentation_metrics(state, demands)
    after = calculate_fragmentation_metrics(next_state, demands)

    return DecisionFragmentationDelta(
        before=before,
        after=after,
        delta_unusable_gpu_milli=(
            after.expected_unusable_gpu_milli
            - before.expected_unusable_gpu_milli
        ),
    )
