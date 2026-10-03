from __future__ import annotations

from typing import Annotated

from pydantic import Field, model_validator

from flexfrag.contracts.cluster import (
    AttributeValue,
    ContractModel,
    Identifier,
)


class RackSpanRateEstimate(ContractModel):
    """Measured aggregate training rate for a specific rack count."""

    distinct_racks: int = Field(ge=1)
    throughput_steps_per_second: float = Field(ge=0, allow_inf_nan=False)
    goodput_samples_per_second: float = Field(ge=0, allow_inf_nan=False)
    observation_count: int = Field(ge=1)
    sources: Annotated[tuple[Identifier, ...], Field(min_length=1)]


class JobConfiguration(ContractModel):
    """One valid resource and performance configuration for a job."""

    configuration_id: Identifier
    gpu_type: Identifier | None = None
    replicas: int = Field(ge=1)
    max_distinct_racks: int | None = Field(default=None, ge=1)
    gpu_milli_per_replica: int = Field(default=1000, ge=0, le=1000)
    gpu_memory_mib_per_replica: int = Field(default=0, ge=0)
    cpu_millicores_per_replica: int = Field(ge=0)
    memory_mib_per_replica: int = Field(ge=0)
    global_batch_size: int = Field(gt=0)
    local_batch_size: int = Field(gt=0)
    accumulation_steps: int = Field(default=0, ge=0)
    predicted_throughput_steps_per_second: float = Field(ge=0)
    predicted_goodput_samples_per_second: float = Field(ge=0)
    rack_span_rates: tuple[RackSpanRateEstimate, ...] = ()
    prediction_uncertainty: float = Field(default=0.0, ge=0)
    interference_sensitivity: float = Field(default=0.0, ge=0)
    energy_joules_per_step: float | None = Field(default=None, ge=0)
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_gpu_request(self) -> JobConfiguration:
        spans = [item.distinct_racks for item in self.rack_span_rates]
        if len(spans) != len(set(spans)):
            raise ValueError("duplicate rack-span rate estimates")
        if any(span > self.replicas for span in spans):
            raise ValueError("rack-span rate exceeds replica count")
        if self.max_distinct_racks is not None and any(
            span > self.max_distinct_racks for span in spans
        ):
            raise ValueError("rack-span rate exceeds maximum distinct racks")
        if self.gpu_milli_per_replica == 0 and self.gpu_memory_mib_per_replica:
            raise ValueError("CPU-only configuration cannot request GPU memory")
        if self.gpu_milli_per_replica == 0 and self.gpu_type is not None:
            raise ValueError(
                "CPU-only configuration cannot specify a GPU type"
            )
        if self.gpu_milli_per_replica > 0 and self.gpu_type is None:
            raise ValueError(
                "GPU configuration must specify a GPU type"
            )
        return self

    @property
    def total_cpu_millicores(self) -> int:
        return self.cpu_millicores_per_replica * self.replicas

    @property
    def total_memory_mib(self) -> int:
        return self.memory_mib_per_replica * self.replicas

    @property
    def total_gpu_milli(self) -> int:
        return self.gpu_milli_per_replica * self.replicas

    @property
    def effective_batch_size(self) -> int:
        """Samples per optimizer step with zero-based accumulation steps."""
        return self.local_batch_size * self.replicas * (
            self.accumulation_steps + 1
        )


class JobSpec(ContractModel):
    """One submitted workload with multiple valid configurations."""

    job_id: Identifier
    application: Identifier
    submission_time_s: float = Field(ge=0)
    total_steps: int = Field(gt=0)
    min_replicas: int = Field(default=1, ge=1)
    max_replicas: int = Field(default=1, ge=1)
    priority: int = Field(default=0, ge=0)
    fairness_weight: float = Field(default=1.0, gt=0)
    preserve_effective_batch: bool = False
    interference_class: Identifier | None = None
    deadline_s: float | None = Field(default=None, gt=0)
    configurations: Annotated[
        tuple[JobConfiguration, ...],
        Field(min_length=1),
    ]
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_job_constraints(self) -> JobSpec:
        if self.min_replicas > self.max_replicas:
            raise ValueError(
                "minimum replicas cannot exceed maximum replicas"
            )

        configuration_ids = [
            configuration.configuration_id
            for configuration in self.configurations
        ]
        if len(configuration_ids) != len(set(configuration_ids)):
            raise ValueError(
                f"job {self.job_id!r} contains duplicate configuration IDs"
            )

        for configuration in self.configurations:
            if not (
                self.min_replicas
                <= configuration.replicas
                <= self.max_replicas
            ):
                raise ValueError(
                    f"configuration {configuration.configuration_id!r} "
                    "has replicas outside the job limits"
                )

        if self.preserve_effective_batch:
            expected_batch = self.configurations[0].global_batch_size
            for configuration in self.configurations:
                if (
                    configuration.global_batch_size != expected_batch
                    or configuration.effective_batch_size != expected_batch
                ):
                    raise ValueError(
                        "batch-preserving job configurations must share "
                        "one effective global batch size"
                    )

        if (
            self.deadline_s is not None
            and self.deadline_s <= self.submission_time_s
        ):
            raise ValueError(
                "deadline must be later than submission time"
            )

        return self

    def configuration_by_id(
        self,
        configuration_id: str,
    ) -> JobConfiguration:
        for configuration in self.configurations:
            if configuration.configuration_id == configuration_id:
                return configuration
        raise KeyError(
            f"unknown configuration ID for job {self.job_id}: "
            f"{configuration_id}"
        )
