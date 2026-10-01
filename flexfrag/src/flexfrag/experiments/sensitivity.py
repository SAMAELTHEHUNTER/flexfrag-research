from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from flexfrag.contracts import ContractModel, Identifier
from flexfrag.experiments.runner import ExperimentResult
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.policies.objective import ObjectiveParameters

WeightName = Literal[
    "fragmentation_weight", "transition_weight", "pending_wait_weight"
]
PolicyName = Literal["reference", "bounded", "milp"]


class SensitivityPoint(ContractModel):
    """One fixed-scenario run at an explicitly recorded objective weight."""

    value: float = Field(ge=0, allow_inf_nan=False)
    result: ExperimentResult


class SensitivityResult(ContractModel):
    """One-factor sweep with common inputs and a common observation horizon."""

    scenario_id: Identifier
    policy_name: PolicyName
    weight_name: WeightName
    original_parameters: ObjectiveParameters
    points: tuple[SensitivityPoint, ...]


def run_weight_sweep(
    scenario: ExperimentScenario,
    policy_name: PolicyName,
    weight_name: WeightName,
    values: Sequence[float],
) -> SensitivityResult:
    """Run each proposed weight with the other scenario inputs unchanged.

    Zero disables that objective component. This is a deterministic
    sensitivity/ablation facility; repeated points do not estimate error.
    """
    if policy_name not in ("reference", "bounded", "milp"):
        raise ValueError("sweep policy must use the scored objective")
    if weight_name not in (
        "fragmentation_weight", "transition_weight", "pending_wait_weight"
    ):
        raise ValueError("unknown objective weight")
    if not values:
        raise ValueError("sweep requires at least one weight")
    parameters = tuple(
        ObjectiveParameters.model_validate(
            {
                **scenario.objective_parameters.model_dump(),
                weight_name: value,
            }
        )
        for value in values
    )
    selected_values = tuple(getattr(item, weight_name) for item in parameters)
    if len(selected_values) != len(set(selected_values)):
        raise ValueError("sweep weights must be distinct")

    points = []
    for value, setting in zip(selected_values, parameters, strict=True):
        variant = ExperimentScenario.model_validate(
            {
                **scenario.model_dump(),
                "objective_parameters": setting.model_dump(),
            }
        )
        points.append(
            SensitivityPoint(
                value=value,
                result=run_scenario(variant, policy_name),
            )
        )
    return SensitivityResult(
        scenario_id=scenario.scenario_id,
        policy_name=policy_name,
        weight_name=weight_name,
        original_parameters=scenario.objective_parameters,
        points=tuple(points),
    )
