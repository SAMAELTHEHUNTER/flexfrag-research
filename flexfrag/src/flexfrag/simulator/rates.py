from __future__ import annotations

from flexfrag.simulator.state import SimulationState
from flexfrag.simulator.topology import predicted_placement_rates


def _training(state: SimulationState, job_id: str) -> bool:
    job_state = state.job_state_by_id(job_id)
    end = job_state.transition_end_time_s
    return job_state.status == "running" and (end is None or end <= state.timestamp_s)


def effective_rates(state: SimulationState, job_id: str) -> tuple[float, float | None]:
    """Return current throughput and goodput for one running allocation.

    Use an exact measured pair when two active single-replica jobs train on
    the same GPU device. Per-job observed rates override measured pair rates.
    Unknown groups retain their supplied allocation predictions.
    """
    allocation = state.allocation_by_job_id(job_id)
    job_state = state.job_state_by_id(job_id)
    throughput = allocation.expected_throughput_steps_per_second
    goodput = allocation.expected_goodput_samples_per_second
    configuration = state.job_by_id(job_id).configuration_by_id(
        allocation.configuration_id
    )
    if configuration.rack_span_rates or configuration.placement_timing_rates:
        throughput, goodput = predicted_placement_rates(
            state.cluster,
            configuration,
            allocation.placements,
            fallback=(throughput, goodput),
        )

    if len(allocation.placements) == 1 and state.gpu_pair_rates:
        placement = allocation.placements[0]
        if placement.gpu_device_id is not None:
            sharing = tuple(
                item
                for item in state.active_allocations
                if len(item.placements) == 1
                and item.placements[0].node_id == placement.node_id
                and item.placements[0].gpu_device_id == placement.gpu_device_id
            )
            if len(sharing) == 2 and all(
                _training(state, item.job_id) for item in sharing
            ):
                first, second = sorted(sharing, key=lambda item: item.job_id)
                gpu = next(
                    device
                    for device in state.cluster.node_by_id(placement.node_id).gpus
                    if device.device_id == placement.gpu_device_id
                )
                profile = next(
                    (
                        item
                        for item in state.gpu_pair_rates
                        if item.first_job_id == first.job_id
                        and item.first_configuration_id == first.configuration_id
                        and item.second_job_id == second.job_id
                        and item.second_configuration_id == second.configuration_id
                        and item.gpu_type == gpu.gpu_type
                    ),
                    None,
                )
                if profile is not None:
                    if job_id == first.job_id:
                        throughput = profile.first_throughput_steps_per_second
                        goodput = profile.first_goodput_samples_per_second
                    else:
                        throughput = profile.second_throughput_steps_per_second
                        goodput = profile.second_goodput_samples_per_second

    if job_state.observed_throughput_steps_per_second is not None:
        throughput = job_state.observed_throughput_steps_per_second
    if job_state.observed_goodput_samples_per_second is not None:
        goodput = job_state.observed_goodput_samples_per_second
    return throughput, goodput


def effective_reward_rate(state: SimulationState, job_id: str) -> float:
    from flexfrag.contracts.performance import require_goodput

    throughput, goodput = effective_rates(state, job_id)
    if state.evaluation_mode == "fixed_work":
        allocation = state.allocation_by_job_id(job_id)
        config = state.job_by_id(job_id).configuration_by_id(
            allocation.configuration_id
        )
        return throughput * config.effective_batch_size
    return require_goodput(goodput)
