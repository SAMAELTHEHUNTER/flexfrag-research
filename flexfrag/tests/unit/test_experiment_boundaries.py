from flexfrag.contracts import ClusterSpec, NodeSpec
from flexfrag.policies import NoOpPolicy
from flexfrag.simulator import (
    ExperimentEndEvent,
    SchedulingTickEvent,
    SimulationEngine,
    SimulationState,
)


def test_experiment_end_records_snapshot_without_new_decision() -> None:
    state = SimulationState(
        cluster=ClusterSpec(
            cluster_id="cluster-1",
            nodes=(
                NodeSpec(
                    node_id="node-1",
                    cpu_millicores=1000,
                    memory_mib=1024,
                ),
            ),
        ),
    )
    engine = SimulationEngine(
        state,
        events=(
            SchedulingTickEvent(
                event_id="start",
                timestamp_s=0.0,
                sequence=0,
            ),
            ExperimentEndEvent(
                event_id="end",
                timestamp_s=10.0,
                sequence=1,
            ),
        ),
        policy=NoOpPolicy(),
    )

    engine.process_next_boundary()
    assert engine.now_s == 0.0
    assert engine.history[0].decision is not None

    engine.process_next_boundary()
    assert engine.now_s == 10.0
    assert engine.history[1].processed_event_ids == ("end",)
    assert engine.history[1].decision is None
    assert engine.history[1].snapshot_metrics is not None
    assert engine.history[1].snapshot_metrics.timestamp_s == 10.0
    assert not engine.has_pending_work
