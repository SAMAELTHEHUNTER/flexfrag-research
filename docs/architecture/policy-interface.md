# FlexFrag Scheduling Policy Interface

## Purpose

All scheduling algorithms use the same normalized interface so the simulator
can compare policies without embedding policy-specific code in the engine.

A policy receives one immutable `SchedulingRound` and returns one immutable
`SchedulingDecision`.

## SchedulingPolicy protocol

Every policy implements:

- `name`: a stable policy identifier used in logs and experiment results.
- `schedule(scheduling_round)`: produces one decision for the supplied round.

The protocol uses structural typing. A policy does not need to inherit from a
specific base class, but it must provide the required property and method with
compatible types.

## Determinism

Given the same scheduling-round input and configuration, a deterministic policy
must produce the same decision.

Policies that later use randomness must receive an explicit experiment seed and
must not depend on global random state. The seed and policy configuration must
be recorded in experiment metadata.

## NoOpPolicy

`NoOpPolicy` is the first baseline and simulator integration policy. It:

- Retains all currently active allocations.
- Does not start pending jobs.
- Does not resize or migrate running jobs.
- Does not preempt jobs.
- Returns pending job identifiers in sorted order.
- Reports allocated-job and pending-job counts.

This policy is intentionally simple. Its purpose is to test the policy boundary,
decision serialization, and deterministic simulator behavior before adding
optimization logic.

## Planned implementations

The common interface will later support:

- FIFO and simple resource-aware baselines.
- Sia-inspired heterogeneous goodput scheduling.
- Synergy-inspired CPU and memory tuning.
- FGD-inspired fragmentation-aware placement.
- A small-scale reference optimization policy.
- The scalable FlexFrag heuristic.
- Ablation variants for uncertainty, interference, fairness, migration cost,
  and fragmentation terms.
