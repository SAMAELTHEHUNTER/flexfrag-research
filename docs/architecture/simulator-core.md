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

## Simulation events

Simulator inputs that occur at specific times are represented by immutable
event contracts.

Every `SimulationEvent` contains:

- A unique event identifier.
- A non-negative simulation timestamp.
- A deterministic sequence number.

`JobSubmissionEvent` carries a complete normalized `JobSpec`. Its event
timestamp must exactly match the job's submission time. Its serialized contract
is published as `schemas/job-submission-event-v0.1.json`.

## Deterministic event queue

`EventQueue` stores future simulation events without using wall-clock time.

Events are ordered by:

1. Simulation timestamp.
2. Sequence number.
3. Event identifier.

This gives deterministic ordering even when multiple jobs arrive at the same
simulation time. Duplicate event identifiers are rejected. The queue supports
non-destructive inspection, removal of the next event, removal of every event
ready at a given timestamp, and deterministic snapshots of its contents.

## Job admission

`apply_job_submission` admits a submitted job into an immutable
`SimulationState`.

Admission requires the event timestamp to match the current state timestamp.
It rejects duplicate job identifiers, creates an initial pending
`JobRuntimeState`, records the submission as the latest transition time, and
stores jobs and runtime states in canonical job-ID order.

Admission does not increment the scheduling-round index because no scheduling
decision has occurred. Existing jobs, runtime states, and active allocations
are preserved, and the original state remains unchanged.

## Event-processing engine

`SimulationEngine` connects the simulation clock, deterministic event queue,
and immutable simulation state.

The engine:

- Initializes its clock from the initial state's timestamp.
- Rejects events scheduled before the current simulation time.
- Exposes pending events in deterministic processing order.
- Processes all events at the next timestamp as one ordered batch.
- Advances simulation time to that batch's timestamp.
- Dispatches each supported event to its state-transition function.
- Preserves the scheduling-round index during event processing.
- Removes events only after the complete batch has been validated.
- Rejects unsupported event types.

Event processing is atomic. The engine first constructs a candidate state
without changing its clock, queue, or published state. If any event in the
batch fails, the original state, current time, and complete event queue remain
unchanged.

The current engine supports `JobSubmissionEvent`. Additional typed events will
be added as progress, completion, restart, and migration behavior is
implemented.

## Progress advancement

`advance_progress` moves an immutable simulation snapshot to a later
simulation timestamp.

For each running job:

- Observed throughput is used when available.
- Otherwise, the active allocation's expected throughput is used.
- Completed steps increase by throughput multiplied by elapsed simulation time.
- Attained service increases only while the job remains active.
- A zero-throughput job accumulates service time without making progress.
- Pending, completed, and failed jobs do not make progress.

When a job reaches its total work, progress is clamped to the exact total,
its status becomes completed, its allocation is released, and its transition
timestamp records the exact calculated completion time. A job that completes
before the target timestamp does not accumulate additional service afterward.

The simulation engine advances progress before applying the event batch at the
new timestamp. Progress and event processing share the same atomic candidate
state, so neither is published if an event in the batch fails.

## Completion prediction and boundaries

`effective_throughput` selects the observed throughput when one is available
and otherwise uses the active allocation's expected throughput.

`predict_job_completion_timestamp` calculates a running job's completion time
from its remaining work and effective throughput. Jobs that are not running or
have zero effective throughput do not have a predicted completion timestamp.

`next_completion_timestamp` returns the earliest predicted completion across
all running jobs.

The simulation engine chooses its next boundary as the earlier of:

- The next queued external event timestamp.
- The next predicted internal completion timestamp.

This allows the engine to stop exactly when a running job finishes, release its
allocation, and expose the resulting state before processing later events.
Multiple completions at the same timestamp are applied together.

`process_next_boundary` returns the external events processed at that boundary.
For a completion-only boundary, it returns an empty tuple. The existing
`process_next_event_batch` method remains as a compatibility alias.

A zero-throughput running job has no completion boundary but can still advance
when another external event moves simulation time forward.

## Policy execution

`SimulationEngine` can optionally receive a `SchedulingPolicy`. After reaching
each submission or completion boundary, the engine:

1. Advances running-job progress to the boundary timestamp.
2. Applies all external events at that timestamp.
3. Converts the resulting candidate state into a `SchedulingRound`.
4. Invokes the configured policy.
5. Validates and applies the returned `SchedulingDecision`.
6. Publishes the resulting state and records the decision.

The policy therefore observes all progress and events from the current
boundary before making its decision. Applying a decision increments the
scheduling-round index, while processing a boundary without a configured
policy does not.

The most recently applied decision is exposed through `last_decision`. It is
`None` before the first successful policy execution and for engines without a
configured policy.

Policy execution is part of the engine's atomic boundary transaction. If the
policy raises an exception or returns an invalid decision, progress, submitted
events, simulation time, queued events, published state, and `last_decision`
remain unchanged.

## Next components

The simulator core will next add:

- Explicit accounting for restart and migration delays.
- Metrics and event-history recording.
- Typed records for completion and scheduling boundaries.
- Deterministic experiment execution and serialization.
