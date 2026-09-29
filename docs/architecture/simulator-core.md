# FlexFrag Deterministic Simulator Core

## Purpose

The FlexFrag simulator evaluates scheduling policies without requiring physical
GPUs. It operates entirely in simulation time and uses immutable validated
state snapshots so experiments can be reproduced and audited.

## SimulationClock

`SimulationClock` is the authoritative source of simulated time.

Properties:

- Time is measured in seconds.
- The default start time is zero.
- Time can advance to an absolute timestamp.
- Time can advance by a non-negative duration.
- Time cannot move backwards.
- Negative, infinite, and NaN values are rejected.
- The clock does not read wall-clock time.

Running the same sequence of clock operations therefore produces exactly the
same timestamps.

## SimulationState

`SimulationState` is an immutable snapshot containing:

- Current simulation timestamp.
- Scheduling-round index.
- Cluster specification.
- Admitted jobs.
- Runtime state for every admitted job.
- Active allocations.

Each snapshot receives a deterministic round identifier such as
`round-000003`.

## State validation

A snapshot converts itself to a `SchedulingRound` during validation. This
ensures that:

- Every job has exactly one runtime state.
- Running jobs match active allocations.
- Allocations reference valid jobs and configurations.
- Node, CPU, memory, GPU type, and milliGPU constraints are satisfied.
- Jobs are not visible before their submission time.
- Progress and transition timestamps are consistent.

Invalid simulator state is rejected before it can be supplied to a policy.

## Immutability

Simulation snapshots and their nested normalized contracts are immutable.
State changes will create new snapshots instead of modifying previous
snapshots. This supports:

- Deterministic replay.
- Debugging and audit trails.
- Comparison of policy decisions from identical inputs.
- Safe experiment result serialization.

## Next components

The simulator core will next add:

- Scheduling-decision validation against the current snapshot.
- Deterministic state transitions.
- Job admission and submission events.
- Progress advancement from predicted or observed throughput.
- Completion, preemption, restart, resize, and migration events.
- Metrics and event-history recording.
