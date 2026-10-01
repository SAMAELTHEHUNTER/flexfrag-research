from pathlib import Path

from flexfrag.cli.experiment import main
from flexfrag.contracts import (
    Allocation,
    ClusterSpec,
    GPUDeviceSpec,
    JobConfiguration,
    JobRuntimeState,
    JobSpec,
    NodeSpec,
    ReplicaPlacement,
    SchedulingRound,
)
from flexfrag.policies import BestFitPolicy, FIFOPolicy


def test_best_fit_packs_half_gpu_with_existing_half() -> None:
    config = JobConfiguration(
        configuration_id="half", gpu_type="a100", replicas=1,
        gpu_milli_per_replica=500, cpu_millicores_per_replica=1000,
        memory_mib_per_replica=1024, global_batch_size=32,
        local_batch_size=32, predicted_throughput_steps_per_second=1.0,
        predicted_goodput_samples_per_second=32.0,
    )
    cluster = ClusterSpec(
        cluster_id="cluster",
        nodes=tuple(
            NodeSpec(
                node_id=node_id, cpu_millicores=2000, memory_mib=4096,
                gpus=(GPUDeviceSpec(
                    device_id=gpu_id, gpu_type="a100", memory_mib=40960,
                ),),
            )
            for node_id, gpu_id in (
                ("node-empty", "gpu-empty"), ("node-half", "gpu-half"),
            )
        ),
    )
    jobs = tuple(
        JobSpec(
            job_id=job_id, application="training", submission_time_s=0.0,
            total_steps=100, configurations=(config,),
        )
        for job_id in ("running", "pending")
    )
    current = Allocation(
        allocation_id="existing", job_id="running", configuration_id="half",
        timestamp_s=0.0,
        placements=(ReplicaPlacement(
            replica_index=0, node_id="node-half", gpu_device_id="gpu-half",
            cpu_millicores=1000, memory_mib=1024, gpu_milli=500,
        ),),
        expected_throughput_steps_per_second=1.0,
        expected_goodput_samples_per_second=32.0,
    )
    scheduling_round = SchedulingRound(
        round_id="round-000000", timestamp_s=0.0, cluster=cluster,
        jobs=jobs,
        job_states=(
            JobRuntimeState(job_id="running", status="running"),
            JobRuntimeState(job_id="pending", status="pending"),
        ),
        active_allocations=(current,),
    )

    best = BestFitPolicy().schedule(scheduling_round)
    fifo = FIFOPolicy().schedule(scheduling_round)
    best_pending = next(a for a in best.allocations if a.job_id == "pending")
    fifo_pending = next(a for a in fifo.allocations if a.job_id == "pending")
    assert best_pending.placements[0].node_id == "node-half"
    assert fifo_pending.placements[0].node_id == "node-empty"
    assert next(a for a in best.allocations if a.job_id == "running") == current
    assert best.preempt_job_ids == ()
    assert best.diagnostics["policy"] == "best_fit"


def test_best_fit_cli_result(tmp_path: Path) -> None:
    scenario_file = Path(__file__).resolve().parents[2] / "examples" / "tiny-gpu.yaml"
    assert main([
        str(scenario_file), "--output-dir", str(tmp_path),
        "--policy", "best_fit",
    ]) == 0
    assert (tmp_path / "tiny-gpu-best_fit.json").is_file()
