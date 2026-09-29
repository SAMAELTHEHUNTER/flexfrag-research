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

## Decision validation

Before changing simulator state, `validate_decision_against_state` verifies that
a policy decision is valid for the current snapshot.

It checks that:

- The decision round identifier matches the state round.
- The decision timestamp matches the state timestamp.
- Every allocation is feasible for the cluster and selected job configuration.
- Every referenced job exists.
- Every pending or running job receives exactly one decision action.
- Only running jobs can be preempted.
- Only already-pending jobs can remain pending.
- Completed and failed jobs receive no scheduling action.

An invalid decision raises `DecisionValidationError` before any state transition
is performed.

## State transitions

`apply_decision` applies a validated scheduling decision and returns a new
immutable `SimulationState`.

The transition rules are:

- A pending job with an allocation becomes running.
- A retained allocation keeps a running job unchanged.
- A preempted running job becomes pending.
- Changing a configuration or placement increments the restart count.
- Changing the physical placement target also increments the migration count.
- Transition timestamps are recorded only when a lifecycle or allocation
  change occurs.
- Active allocations are stored in deterministic job-ID order.
- The scheduling-round index increases by one.
- The original state remains unchanged.

Allocation identifiers are metadata and do not independently cause a restart.
The transition logic compares selected configurations and replica placements
instead.

## Next components

The simulator core will next add:

- Job admission and submission events.
- Progress advancement from predicted or observed throughput.
- Completion events.
- Explicit accounting for restart and migration delays.
- Metrics and event-history recording.
- Deterministic experiment execution and serialization.
