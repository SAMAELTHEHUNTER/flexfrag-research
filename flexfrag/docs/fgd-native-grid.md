# Frozen 2000-case native FGD component grid

Protocol: `fgd-component-grid-v1`. This extends the eight hand-computed cases with
a deterministic, byte-pinned matrix. It executes the original ATC23 score helper
and fragmentation utilities; it does not change the Python score port or wrapper.
It is additional component regression coverage, not a new GPU performance
holdout, a scheduler benchmark, or full Kubernetes parity.

## Fixed inputs before results

The Cartesian product contains:

| Dimension | Values |
| --- | --- |
| Free milli-GPU vectors | `[1000]`, `[500]`, `[250,1000]`, `[500,1000]`, `[1000,500]`, `[1000,1000]`, `[0,1000,500]`, `[249,500,751,1000]`, `[0,0]`, `[1000,1000,1000,1000]` |
| Free CPU millicores | 0, 999, 1000, 1999, 4000 |
| Node GPU type | T4, V100 |
| Arriving request | CPU 1000 / GPU 250, 500 or 1000 on one T4; CPU 2000 / two full T4 GPUs; CPU 1000 / GPU 250 on one wildcard-type GPU |
| Historical distributions | Four distributions listed below |

10 × 5 × 2 × 5 × 4 = 2000 cases. GPU amounts are free shares on full-capacity
1000 milli-GPU devices; zero means no share is available. Requests, historical
weights and ordering are fixed by the generator. There is no random seed,
case selection based on score outputs, or removal of cases that fail to match.

Historical request notation is `(CPU millicores, milli-GPU per device, devices,
GPU type, probability)`. An empty GPU type is a wildcard:

1. `(1000, 500, 1, wildcard, 1.0)`.
2. `(1000, 250, 1, wildcard, 0.25)` and `(2000, 1000, 1, T4, 0.75)`.
3. `(500, 500, 1, T4, 0.5)` and `(1000, 1000, 2, V100, 0.5)`.
4. `(1000, 249, 1, wildcard, 0.1)`, `(3000, 751, 1, wildcard, 0.2)` and
   `(1000, 1000, 2, T4, 0.7)`.

The complete serialized input set is written to `cases.json` before native or
ported score evaluation. Its SHA256 is fixed by a regression test:

`41c6517106aea3083bdb3d6b18c9b03e28d2103568d1cda2a592596ba6e5b128`

A protocol change must be explicit; this digest must not be silently updated to
hide unexpected native results. The native run also checks that the persisted
input and injected fixture bytes remain unchanged during execution.

## What the native test executes

The Go overlay calls the upstream GPU-type and capacity utilities and an aggregate
CPU check to establish the score helper's preconditions. For eligible cases it
calls `calculateGpuShareFragExtendScore` directly. It also measures native
fragmentation before placement and after the selected device allocation.
For ineligible cases, no score-helper result is invented. Their score, device
IDs and after-fragmentation remain null. Native fragmentation before placement
is still compared. Every case checks that native scoring leaves node input
resources unchanged.

The Python checker compares:

- Helper-precondition eligibility.
- Native integer score and ordered GPU IDs for eligible cases.
- Native versus ported initial fragmentation for all cases and final fragmentation
  for eligible cases, with relative tolerance 1e-12 and absolute tolerance 1e-9
  milli-GPU. Scores and device IDs must match exactly.

The verified result for this protocol and locked ATC23 source is:

| Result | Count |
| --- | ---: |
| Matched cases | 2000 |
| Score-helper eligible cases/native helper calls | 536 |
| Ineligible precondition cases | 1464 |
| Mismatches | 0 |

These preconditions are not the complete Kubernetes filter stack. The grid does
not exercise host RAM, VRAM requests, CPU-only jobs, shared-GPU multi-replica
requests, mixed device types within one node, inter-node selection, arrival
queues, migrations or training-progress dynamics. The wrapper's separate
multi-job work-conservation tests remain necessary.

## Run with the existing compiler and checkout

From `flexfrag/`:

```bash
python -m flexfrag.cli.probe_fgd_grid \
  --lock ../setup/upstream-baselines.lock.json \
  --checkout "$HOME/flexfrag-upstreams-001/fgd" \
  --fixture ../setup/native-fgd/flexfrag_grid_test.go \
  --go-binary "$HOME/.local/opt/flexfrag-go1.20.14/bin/go" \
  --run-directory ../results/native-fgd-grid-001
```

The run directory must be new. The runner uses the existing pinned Go 1.20.14
compiler, vendored dependencies, a reusable build cache and `-count=1`. It does
not install dependencies or start GPU training. Source audits run before and
after execution. Compilation is limited to one package at a time with Go execution
parallelism of two. The existing eight-case fixture and reports remain separate.

The run retains inputs, overlay fixture/mapping, Go JSON logs, native observations,
`parity.json`, and `execution.json`. The execution report includes source/compiler/
protocol hashes and digests for every evidence artifact. Missing, duplicate,
misordered or malformed results prevent a passing report. A mismatch retains the
case details and returns a nonzero CLI exit. Compilation or timeout failures also
retain logs; the timeout is 1200 seconds.

A passing report still leaves `full_scheduler_parity_verified` and
`ready_for_paper_comparison` false. Deterministic component coverage is useful
correctness evidence for the declared adaptation, but it does not certify every
possible input or reproduce the original paper's performance results. Fingerprints
establish internal consistency, not independent authentication of supplied files.

## Next project step

The declared FGD CPU/GPU component now has both hand-computed and broader native
coverage. Continue with the pinned Synergy native allocation/progress fixture,
then its explicitly scoped adapter; Sia retains its distinct goodput/epoch and
batch-rounding gate. A common workload and baseline protocol must precede any
paper comparison. The old RTX4050 quota holdout and its timing/model limitations
remain unchanged; this grid neither consumes nor replaces it.
