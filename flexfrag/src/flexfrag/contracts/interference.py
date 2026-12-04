from __future__ import annotations

from pydantic import Field

from flexfrag.contracts.cluster import ContractModel, Identifier


class GPUPairRateEstimate(ContractModel):
    """Observed rates for two exact single-replica jobs sharing one GPU."""

    first_job_id: Identifier
    first_configuration_id: Identifier
    second_job_id: Identifier
    second_configuration_id: Identifier
    gpu_type: Identifier
    observation_count: int = Field(ge=1)
    sources: tuple[Identifier, ...]
    first_throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    first_goodput_samples_per_second: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
    second_throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    second_goodput_samples_per_second: float | None = Field(
        default=None, ge=0, allow_inf_nan=False
    )
