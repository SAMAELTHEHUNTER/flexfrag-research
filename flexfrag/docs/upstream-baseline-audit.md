# Locked upstream baseline sources and adapter gates

This step verifies source versions before implementing baseline adapters. It does
not execute Sia, FGD or Synergy, reproduce their paper results, or establish
behavioral parity. The six existing local comparison policies are unchanged.

## Locked sources

`setup/upstream-baselines.lock.json` pins these repositories and eight selected
source/configuration files per repository, with SHA256 digests. Source inspection
date: 2026-12-04. Branch labels explain the selection; full commit IDs determine
what is fetched, so later branch movement does not change the selected source.

| Baseline | Official artifact repository | Locked commit | Selection |
| --- | --- | --- | --- |
| Sia | https://github.com/siasosp23/artifacts | `aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70` | Main at inspection |
| FGD | https://github.com/hkust-adsl/kubernetes-scheduler-simulator | `aceb78941f089eb7f9380c03c472e4c2e78cdbc9` | ATC23 release tag |
| Synergy | https://github.com/msr-fiddle/synergy | `1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c` | Master at inspection |

The lock covers source identity, not a fully reproducible runtime environment.
Dependency packages, solver versions and runtime options will need separate locks
when native fixtures are executed. Selected-file digests are not signatures.

## Source findings that affect work semantics

### Sia

At the pinned revision, `sia-simulator/multi_simulator.py` selects `SiaPolicy`
from `sia.py` for the `sia` policy; `sia_fix` is a distinct option. The simulator
README and `run_experiment.sh` define its native invocation. `job.py` advances
application progress using modeled goodput and completion epochs. Its batch
selection includes ceiling operations for replica-local batches and accumulation.

Adapter gate: preserve the actual effective batch, not just the requested target.
Reject unrepresentable configurations, including the already tested 320 versus
336 sample mismatch. The current throughput-only RTX4050 data cannot supply
unmeasured statistical efficiency or reproduce native learning-goodput progress.
A fixed-work adaptation must be named and documented as an adaptation; it must
not be reported as native Sia convergence behavior. GPU allocations, scheduling
intervals and restart costs also need explicit mappings.

Source: [native job model](https://github.com/siasosp23/artifacts/blob/aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70/sia-simulator/job.py).

### FGD

At the ATC23 revision, `pkg/simulator/plugin/fgd_score.go` implements the Kubernetes
node-score and GPU-selection plugin. Its score depends on the change in expected
GPU fragmentation, using the typical-pod distribution. `example/test-scheduler-config.yaml`
explicitly enables `FGDScore` and configures GPU selection. Its resource structures
contain CPU and GPU-share fields; host-memory fields in `pkg/type/resource.go`
are commented out. They do not establish host-memory sensitivity.

Adapter gate: first reproduce native placement decisions with the same resource
state, feasible-node set and historical demand distribution. A generic Best-Fit
heuristic is not FGD. This score alone does not define the complete training
progress, arrival/completion loop, gang semantics or memory-aware scheduler
needed for a JCT comparison. Adding those mechanisms requires a declared common
wrapper and distinct labels for any extension. Keep placement-quality and
end-to-end training metrics separate until that wrapper is validated.

Source: [native score plugin](https://github.com/hkust-adsl/kubernetes-scheduler-simulator/blob/aceb78941f089eb7f9380c03c472e4c2e78cdbc9/pkg/simulator/plugin/fgd_score.go).

### Synergy

The pinned simulator README describes homogeneous server configuration.
`simulator/schedulers/fifo_synergy_new.py` exposes separate fair, tune and opt
options; `simulator/resources/cluster.py` dispatches tuning allocation.
`simulator/jobs/job.py` stores total/executed iterations, iteration time and
resource-dependent speedup. Timed allocation uses floor division into iteration
progress, so native round behavior can differ from continuous step advancement.

Adapter gate: specify FIFO plus tuning versus FIFO plus proportional/fair
allocation explicitly. Do not equate elapsed duration with iteration count or
silently assume a memory-unit conversion. Verify CPU/memory allocation mapping,
round-boundary progress, placement penalties and completion accounting. Our
current fixed-memory CPU experiment does not validate a memory-sensitive
performance surface or heterogeneous Synergy behavior.

Source: [native job model](https://github.com/msr-fiddle/synergy/blob/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/simulator/jobs/job.py).

## Fetch and audit

From `flexfrag/`, with Git available:

```bash
python -m flexfrag.cli.audit_upstream_baselines \
  --lock ../setup/upstream-baselines.lock.json \
  --checkout-root "$HOME/flexfrag-upstreams-001" \
  --fetch \
  --output ../results/baseline-source-audit-001.json
```

`--fetch` requires a new checkout-root directory. It fetches the exact commit for
each repository into its own detached checkout. It never resets an existing
checkout, installs dependencies, imports upstream Python modules, compiles Go,
starts GPU training or runs native policies. A failed fetch leaves its partial
directory for inspection; choose a fresh directory for a new attempt.

Omit `--fetch` to audit existing checkouts named `sia`, `fgd` and `synergy`.
The audit checks repository-root identity, exact HEAD, Git cleanliness including
nonignored untracked files, and all 24 selected-file digests. Symlinked reviewed
files are rejected. Ignored build files are outside this source-only check.
A failure returns exit status 1 and retains a JSON report. Invalid lock input is
rejected before fetching. Successful checks still record:

```json
{
  "native_policy_executed": false,
  "decision_parity_verified": false,
  "ready_for_comparison": false
}
```

## Next implementation order

1. FGD: native placement fixture, then common-wrapper admission/completion checks.
2. Synergy FIFO+tune: native resource-allocation and iteration-progress fixture.
3. Sia: native allocation fixture and explicit decision on fixed-work adaptation
   versus separately validated learning-goodput evaluation.

Every adapter must retain arrivals, declared work, effective batches, resource
constraints, transition semantics, horizon and unfinished-job accounting. Use the
existing independently calculable multi-job fixtures as common accounting checks,
then add native decision comparisons. Do not tune policies or performance models
against the old quota holdout and present it as a new independent test.

The thesis target remains integrated heterogeneous GPU/CPU/memory scheduling.
Source auditing is one reproducibility prerequisite; measured calibration,
assumed cluster-scale behavior and native-baseline parity remain separate claims.
