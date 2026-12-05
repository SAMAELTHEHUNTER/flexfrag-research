# Bounded fixed-work Sia rigid adapter

`sia_rigid_adapter` is an opt-in adaptation of the inspected rigid GPU-type
objective into the shared continuous fixed-work engine. It advances proposal
item 8's constrained baseline integration. It does not claim full Sia parity,
adaptive GPU-count behavior, statistical-efficiency measurement or physical
scheduler gains.

## Decision component and retained native evidence

`policies/sia_rigid_core.py` independently formulates the bounded rigid objective
with binary variables and the existing core PuLP/CBC backend. It does not call
the test oracle or import the legacy native scientific environment. The port
is checked against the previously retained original CVXPY/CBC outputs and
independent exhaustive optimum sets for all eight native snapshots.

Source commit: `aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70`. The native fixture,
runner, exhaustive oracle and frozen input sources are unchanged. The retained
checker reconciles their hashes, recorded source audits, fixed inputs, logs,
raw observations and annotated native report before comparing ported decisions.
This establishes local evidence consistency; it is not signed attestation or a
fresh audit of an upstream checkout's current state.

The component supports at most three eligible rigid jobs, GPU counts 1/4/8,
two ordered types and capacities `(4,4)` or `(8,4)`. It uses the default 30 s
rigid damping regime, not the original name-dependent restart-penalty selector.
The supported exponents are -0.5 and 1; signed no-allocation penalty is 1.1.
Normalized scores are powered, rounded using scaled round-to-even cent units
and capped at 3000. Integer cent coefficients avoid extra objective roundoff
in the new binary formulation. General bit-for-bit floating-point equivalence
outside recorded cases is not claimed. A non-optimal/timeout solve raises;
it is not silently replaced by a different heuristic.

When native optima tie, the port may select a different optimal assignment.
Parity means optimum-set membership and objective equality, not identical
CBC tie order. The committed recorded-case JSON contains actual original
snapshot outputs for offline regression checks; unit checks also use the
independent exhaustive oracle. No native placement port is claimed.

## Common configuration/resource contract

Example settings:

```yaml
sia_rigid_adapter_settings:
  gpu_type_order: [slow, fast]
  cpu_millicores_per_gpu: 1000
  memory_mib_per_gpu: 100
```

Both resource units are explicit common units, with no native memory-unit
conversion. Every node has four identical full-capacity GPU devices and host
capacity exactly four times those CPU/memory amounts. The first type has one
or two nodes; the second has one. Therefore the host constraints are equivalent
to the GPU reservations in this restricted domain; every returned complete
allocation is still checked by the common CPU/memory/GPU validator.

Each job supplies exactly one configuration per ordered GPU type, with fixed
replica count and preserved effective global batch. Local batch/accumulation
must also match across types. All replicas reserve the declared proportional
CPU/memory, and every configuration needs a positive supplied step rate. Within
one job, normalized fixed-batch step-rate ratios equal its sample-rate ratios;
no gradient statistics or missing rates are invented. Zero-rate normalization,
missing/duplicate type configurations, elastic counts, VRAM requests, fractional
sharing, placement/rack rates, pair interference, observed-rate overrides,
nondefault priority/fairness/deadlines and nonzero transition costs are rejected.
More than three simultaneously eligible jobs fails explicitly; no queue is
silently truncated.

The wrapper normalizes rates for both types even if a type lacks capacity for
a job, matching the inspected native rigid objective. The capacity constraints
then exclude that assignment. Placement preserves resident devices when the
type/configuration is unchanged; new or moved jobs pack deterministic node/device
IDs, with larger jobs first. This deterministic mapper is a wrapper choice,
not verified native placement-order equivalence. Scalar per-type/count rates
are supplied assumptions, not validated distributed/topology performance.

## Safe transitions and progress

The shared engine alone advances work and completion. Residents without an
explicit current `SafeIterationEvent` are locked to their existing type and
kept on the same devices. The core's lock constraint is reused as a wrapper
safe-point guard; it does not assert that the native job was checkpointing.
At an attested boundary a job can move or be preempted; common validation and
restart/migration counters apply. No event is fabricated and no completed work
is rolled back. The native 30 s decision damping is an inherited heuristic;
actual transition delays in this initial adapter are zero. Neither is a measured
physical migration/restart cost.

Direct-runner tests start from two completed steps. Without an attested boundary
the job stays on slow GPUs and completes at 6 s. With a matching event at 2 s it
moves, completes at 3 s, preserves 64 initial plus 128 newly processed samples,
and records one restart/one migration. These events are trajectory-specific;
they must not be copied blindly across different policy rate trajectories.

## Full and truncated common-runner oracles

Synthetic workload: a needs four GPUs, 6 steps, batch 32, slow/fast rates 1/4;
b needs four GPUs, 4 steps, batch 32, rates 1/2; c needs one GPU, 3 steps, batch
16, rates 1/1. Initially the unique optimum is a on fast and b on slow. Job a
finishes at 1.5 s, c starts on fast then, b finishes at 4 s and c at 4.5 s.
Total work is `6*32 + 4*32 + 3*16 = 368` samples; mean JCT is 10/3 s.

At horizon 2 s, only a is complete: observed work is 264 samples, remaining work
104, and completed-only JCT is 1.5 s. The existing comparison layer leaves paired
JCT differences unset when completed job cohorts differ. Learning goodput stays
null for every policy in both fixtures.

The native decision checker and shared comparisons run from `flexfrag/`:

```bash
python -m flexfrag.cli.check_sia_rigid_parity ../results/native-sia-rigid-mip-001 --fixture ../setup/native-sia/rigid_mip_fixture.py --lock ../setup/upstream-baselines.lock.json --output ../results/sia-rigid-adapter-001/parity.json
python -m flexfrag.cli.compare examples/sia-rigid-fixed-work-queue.yaml examples/sia-rigid-fixed-work-queue-truncated.yaml --policies fifo sia_rigid_adapter reference bounded milp best_fit noop --output ../results/sia-rigid-adapter-001/comparison.json
```

No new dependencies or GPU run are needed. The first command reuses retained
native evidence and must write a new output outside it. CLI default policy sets
are unchanged. Existing constrained FGD/Synergy wrappers have different supported
domains; their different fixture results must not be aggregated as one common
baseline benchmark. A shared baseline/workload protocol remains required.

Diagnostics identify the adaptation, upstream source, decision-port hash,
objective, safe-point locks and damping/delay assumptions. Native full-scheduler
parity, physical validation and paper-comparison readiness remain open. Next:
freeze the shared baseline protocol/support matrix, broaden independent coverage
where required, and validate workload/profile assumptions before research claims.
