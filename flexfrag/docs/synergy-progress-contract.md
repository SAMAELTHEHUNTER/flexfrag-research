# Synergy progress parity and common-runner adaptation contract

This continuation addresses proposal item 8, the Synergy baseline mapping. It
reuses the eight native cases already executed at the pinned upstream commit
`1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c`. It adds a bounded progress port
and retained-evidence reconciliation, not a resource-allocation policy.

## Why a progress mapping is necessary

The original `Job.allocate` component converts each round into an integer number
of iterations and clips at total work. The native fixture also checks the
peer-TUNE path, which rolls back the peer's speculative round and recomputes it
under its new resources. In contrast, FlexFrag's shared engine integrates rates
continuously and stops at exact completion boundaries.

| Controlled example | Native component semantics | Existing shared engine semantics |
| --- | --- | --- |
| Baseline iteration 2 s, two fair rounds of 1 s with release between them | `floor(1/2) + floor(1/2) = 0` iterations; attained time 2 s | 0.5 steps/s for 2 s gives 1 step |
| Total work 3 iterations, effective iteration 1 s, supplied round 5 s | Clips progress to 3; attained time is 5 s | Completes at 3 s, so JCT is 3 s for submission at 0 |
| A peer changes from speedup 2 to proportional speedup 1 within planning of a 5 s round | Undo 5 speculative iterations, recompute 2; attained time remains 5 s | Planning must finish before actual work advances; already executed work cannot be removed |

Tests execute the actual common engine for the first two contrasts, alongside
the independent round-progress port. Neither native attained service time nor
its remaining-duration helper is relabelled as measured JCT.

## Bounded progress port

`policies/synergy_progress.py` independently implements the inspected equations:

- finite-duration rounds on one server, no placement penalty;
- fair progress ignores the declared speedup; demand progress divides the
  baseline iteration time by it;
- integer flooring per round, clipping at total iterations and charging the
  entire supplied round duration;
- checkpoint rollback and reallocation for the same speculative round;
- release keeps completed progress and drops rollback eligibility;
- native fair and speedup remaining-duration values are retained separately.

The immutable checkpoint wrapper deliberately rejects stale or repeated
rollback. It is checked against the fixture's equal-duration peer rollback,
not arbitrary upstream time-subtraction inputs, deployment callbacks, multi-node
penalties, `time=None` allocation-to-completion, or all possible job states.

`check_synergy_progress` compares 8 cases, 11 cluster snapshots and 13 job
snapshots with retained native observations. **The TUNE branch selections are
explicitly declared case inputs**: own fallback and peer reallocation are
selected by the frozen fixture case, not by an implemented allocation algorithm.
The port does not emit CPU/memory allocations or select a scheduling order.
Thus this is progress parity conditional on those branches. Allocation-decision,
branch-selection and full scheduler parity remain false.

## Declared common comparison contract

The emitted report includes `synergy-fixed-work-adaptation-v1`:

1. A future constrained Synergy allocation adapter will plan a complete decision
   before advancing time. Native speculative progress is used only for component
   verification; it must not be loaded into common engine job states.
2. All compared policies use the existing shared continuous progress and exact
   completion boundaries. Published native round-based outputs must be reported
   separately from this adaptation. This choice does not claim that continuous
   progress reproduces the full native scheduler's completion times.
3. Each selected resource configuration needs its own supplied throughput and a
   preserved effective global batch. Synthetic speedup 2 from these component
   cases cannot supply missing rates, statistical efficiency or learning goodput.
4. Native GB-labelled memory ledger values and common MiB values need an explicit
   conversion/domain declaration. The component fixture is not a physical memory
   model or proof of general capacity enforcement.
5. The allocation adapter is not yet implemented or registered in `compare`.
   Allocation parity, full scheduler parity and paper-comparison readiness stay
   false. The progress helper does not change any existing policy or engine.

These are the mapping rules for subsequent implementation, not evidence that
an unimplemented adapter already enforces them. The next implementation gate is
the bounded allocation/TUNE decision component with independent native decision
checks, followed by common-runner work conservation and JCT tests. Sia's mapping,
shared workload/evaluation protocol and broader physical validation remain open.

## Run against existing native evidence

From `flexfrag/`, with the existing venv activated:

```bash
python -m flexfrag.cli.check_synergy_progress ../results/native-synergy-fixture-001 --fixture ../setup/native-synergy/allocation_fixture.py --lock ../setup/upstream-baselines.lock.json --output ../results/synergy-progress-001/parity.json
```

This needs neither GPU training, NumPy imports, a solver, nor a new native run.
It checks the supplied/captured fixture, original native runner, source-lock
identity, recorded before/after source audits, fixed cases/oracles, evidence
file hashes, runtime controls and primary imported native source hashes. It
reconciles all native oracle observations before comparing ported progress.
The output must be new and outside the native evidence directory.

Hashes establish local consistency and link the report to source bytes. This
is not signed third-party attestation, a fresh audit of a current upstream
checkout, or physical timing certification. Do not edit the native report to
make checks pass; retain failed evidence and diagnose the mismatching file.

The output explicitly records the limited progress scope, declared adaptation
contract, source hashes and false allocation/full-scheduler readiness flags.
