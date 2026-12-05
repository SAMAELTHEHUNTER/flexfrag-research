# Bounded Synergy allocation decisions and native grid

This advances proposal item 8 from declared TUNE branches to decisions computed
from resource state. The new port is a speculative, single-server allocation
component, checked against original `Cluster`/`Job` methods at upstream commit
`1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c`. It is not yet a `compare` policy.

## Explicit domain

`policies/synergy_allocation.py` supports exactly one homogeneous server with
2 whole GPUs, 8 CPU cores, 400 upstream GB-labelled memory ledger units, storage
capacity 200 and network capacity 40. Every job needs one GPU, has storage demand
50, base iteration time 2 s and initial synthetic speedup 2. Memory is not MiB
or GPU memory; no implicit conversion or physical capacity enforcement is added.
The component compares resource reservations and progress, not device IDs.

The `SYNERGY_RANDOM` resource path is implemented for fresh speculative plans:

1. Without TUNE, choose proportional resources when `fair=True`, otherwise the
   declared demand. Under TUNE, the native explicit demand vector overrides the
   proportional resource choice, even when the progress flag is `fair=True`.
2. If the demand does not fit, test whether any CPU/memory/storage demand exceeds
   its per-GPU fair amount. If so, replace all three with proportional amounts
   and reset speedup to 1. This can increase memory while reducing CPU.
3. If this still does not fit, adjust the one resident peer to its corresponding
   fair resources, undo/recompute its speculative progress, then allocate the
   arriving job. The two-GPU/one-GPU-per-job domain permits at most one peer;
   multi-peer sorting and cross-server selection are outside this port.
4. Commit a complete valid plan. Unsupported paths raise before committing
   resource/progress changes. Ordinary non-TUNE infeasibility returns false.

There is no dispatch on case IDs and no lookup of expected/native output when
choosing a branch. Registered job IDs can be arbitrary unique integers.

GPU exhaustion under TUNE, incremental GPU allocations, unequal speculative
round durations for peer tuning, and TUNE after a resource release are rejected.
The last restriction avoids pretending to reproduce the original scheduler's
round-list reset/lifecycle using the standalone Cluster component. Release and
non-TUNE reallocation are checked on the retained short-round case.
Native final-failure/process-exit behavior is not reproduced by the port.

This component plans allocations in memory. Its round-progress bookkeeping must
never rewrite completed work in the live common engine. The existing
[progress adaptation contract](synergy-progress-contract.md) remains in force:
future comparisons use the same continuous engine for every policy, explicit
configuration rates and preserved effective batches.

## Frozen native matrix

Protocol: `synergy-single-server-allocation-grid-v1`.

| Dimension | Fixed values |
| --- | --- |
| CPU demand | 1, 2, 4, 6, 10 |
| Native memory demand | 50, 100, 200, 300 |
| Request shapes | All 20 CPU × memory combinations |
| Single-job cases | All fair/TUNE flags, except nonfair/non-TUNE CPU-10 failures: 76 |
| Two-job cases | All 20 × 20 ordered request pairs; nonfair TUNE; fresh plan: 400 |
| Work/time | 20 iterations; one 5 s allocation per job |

Total: 476 cases, 876 state snapshots and 1676 job snapshots. Each TUNE call
has a free GPU and the pair is feasible after proportional fallback. The four
single-job non-TUNE CPU-10 failures are explicitly excluded because the retained
native driver requires successful allocation. Failure/unsupported-domain
behavior is tested separately in Python, not claimed as native grid parity.

Serialized `cases.json` SHA256:
`5722a6edcfea8e409e34b6f823e332b396f767cf55e79b5128feb2855b8ab695`.
The input bytes are pinned in the runner and unit checks. No cases are filtered
based on native output, fitted performance rates or scheduler scores. This is a
synthetic regression matrix, not an independent physical-performance holdout.

The original eight hand-computed cases are first reconciled using their retained
native evidence. The port now chooses their resource branches from capacities
and demands. Then the unchanged native fixture executes all 476 new inputs;
all reservation vectors, free resources and progress fields are compared.
Original transitive source hashes and before/after checkout audits are retained.
The compatibility controls remain isolated Python 3.10, NumPy 2.2.6, Mapping
alias, disabled bytecode and a zero-access disabled-NUMA guard.

## Execute

With the existing venv activated, from `flexfrag/`:

```bash
python -m flexfrag.cli.probe_synergy_allocation --lock ../setup/upstream-baselines.lock.json --checkout "$HOME/flexfrag-upstreams-001/synergy" --fixture ../setup/native-synergy/allocation_fixture.py --native-reference ../results/native-synergy-fixture-001 --run-directory ../results/native-synergy-allocation-001
```

No GPU training, solver, new source fetch or dependency change is required.
Use a new run directory outside both upstream and retained reference evidence.
Failures retain logs and a final source audit. Success requires matching the
previous eight cases, the whole new grid and unchanged source identity.

The report's branch counts come from the port's diagnostics; internal native
branch-call traces are not instrumented or claimed. Passing establishes output
parity for the declared component domain/cases, not the native FIFO scheduler,
heterogeneous placement, multi-GPU jobs, calibrated profiles or comparative JCT.
No common-runner policy or default policy set is changed. Learning goodput stays
null and paper-comparison readiness stays false.

Next gate: connect bounded resource choices to explicit common configurations
and supplied rates, with unit/domain guards, then verify work conservation and
JCT through the shared engine before comparative experiments.
