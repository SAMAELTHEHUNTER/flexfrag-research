# Constrained Synergy TUNE adapter in the shared fixed-work engine

`synergy_tune_adapter` is an opt-in comparison policy using the native-checked
single-server resource component. It maps selected CPU/memory reservations to
explicit job configurations and supplied rates. It advances proposal item 8's
common-runner integration gate; it does not reproduce the full native scheduler
or establish physical scheduler performance.

## Mapping contract v2

`synergy-fixed-work-adaptation-v2` implements the earlier progress-mapping rules
with explicit safe-point deferral and a bounded configuration catalog. The older
v1 progress-only report and component-grid flags describe those reports' limited
scope; neither certifies this new wrapper. The native component/progress sources
and frozen-grid inputs are unchanged by this continuation.

Required scenario settings:

```yaml
synergy_adapter_settings:
  native_memory_unit_mib: 1
  preferred_configuration_ids:
    a: a-preferred
    b: b-both
    c: c-preferred
```

The memory scale is mandatory, positive and integral: a declared native ledger
unit corresponds to that many common MiB. This is an explicit normalization,
not an assumed conversion of the artifact's GB-labelled numeric ledger. The
example's scale 1 is synthetic. With scale `u`, the one homogeneous node must
have 8000 CPU millicores, memory `400*u` MiB and two full-capacity GPU devices.
This does not describe the user's one-GPU laptop or reuse its quota measurements.

For every job, the settings identify the exogenous preferred configuration.
The adapter does not learn or optimize this preferred demand. Each job supplies
exactly the preferred and proportional resource configurations, with one shared
configuration allowed when they coincide. Proportional means CPU 4000 millicores
and memory `200*u` MiB. Duplicate resource vectors, missing configurations or
missing throughput fields fail. Both selected rates come from those explicit
configurations; synthetic native speedup never supplies a rate.

The supported preferred requests are the frozen grid's CPU values 1, 2, 4, 6, 10
and memory values 50, 100, 200, 300 native units. Jobs use one whole GPU, one GPU
type per node, preserved effective global batch, identical local-batch and
accumulation settings across their configurations, default priority/fairness
and no deadlines. GPU sharing, VRAM requests, replica changes, rack/placement
rates, pair interference, observed-rate overrides, transition delays and
fairness/history windows are rejected. Storage/network remain the bounded
component's fixed bookkeeping; they are not modeled physical services.

## Admission and safe reconfiguration

On each shared event boundary, eligible jobs are ordered by submission time,
then job ID; the first two are planned with the resource component. These tie
rules/event triggers are wrapper choices, not verified native FIFO lease timing.
The component's finite-round progress is discarded completely. The common
engine alone advances actual work, completion time, pending time and metrics.

Resident jobs retain their GPU device IDs. Unchanged allocations are reused.
Changed configurations require the existing engine's explicit `SafeIterationEvent`
attestation at the same timestamp. If any resident change lacks it, the entire
proposed plan is deferred, current allocations are kept, and pending jobs remain
queued. This intentionally conservative rule can defer admission even if another
plan would fit; it must not be hidden in performance claims. No safe event is
fabricated from an integer-looking step count. Preemption of residents is rejected.

The YAML examples do not inject safe events. A separate direct-runner test uses
a genuine checked safe event to verify reconfiguration, no lost work, one restart
counter increment, and no device migration. Such attestations depend on each
policy's trajectory; do not copy a policy-specific completed-step event across
comparisons whose rates/progress differ. Nonzero transition-cost modeling for
this adapter remains outside the declared domain.

## Independently calculable examples

Both example files use the same three jobs and explicit synthetic rates:

| Job | Steps × batch | Preferred CPU / memory / steps per s | Proportional CPU / memory / steps per s |
| --- | --- | --- | --- |
| a | 6 × 32 | 6 / 100 / 2 | 4 / 200 / 1 |
| b | 4 × 32 | 4 / 200 / 2 | same configuration |
| c | 3 × 16 | 2 / 100 / 1.5 | 4 / 200 / 0.75 |

At time 0, peer tuning selects proportional a and b. Job b finishes at 2 s.
Replanning would upgrade a and admit c, but a lacks a safe event, so the plan is
deferred. Job a finishes at 6 s; c then finishes at 8 s. The full horizon is
12 s: JCTs are a=6, b=2, c=8, mean 16/3 s. Total work is
`6*32 + 4*32 + 3*16 = 368` samples. No learning goodput is inferred.

At the truncated 3 s horizon, only b is complete. Observed work is 224 samples,
remaining work is 144, and completed-only mean JCT is 2 s. Unfinished a/c are
not assigned a completion time. With an explicitly attested a step boundary at
2 s in the direct API test, a/c both complete at 4 s; all 368 samples are still
conserved. Another test sets a's proportional rate to 0.4, independently of
native speedup, and checks the resulting fractional progress.

## Run and interpret

```bash
python -m flexfrag.cli.compare examples/synergy-fixed-work-queue.yaml examples/synergy-fixed-work-queue-truncated.yaml --policies fifo synergy_tune_adapter reference bounded milp best_fit noop --output ../results/synergy-adapter-001/comparison.json
```

CLI defaults are unchanged. The rigid-catalog FGD adapter cannot consume the
same two-configuration jobs, so it is not included in this integration fixture.
A common published-baseline workload protocol remains a separate requirement.
The new examples are conservation/JCT oracles, not a ranking benchmark.

Decision diagnostics retain the adaptation ID, upstream commit, unchanged
resource-port SHA256, memory scale, proposed branch trace and deferral flag.
Native full-scheduler parity and physical-performance validation remain false.
Next gates include Sia's explicit fixed-work mapping, a common baseline protocol,
independent workload/profile validation and the proposal's remaining physical
and heterogeneous scheduling evaluation. This does not close those gates.
