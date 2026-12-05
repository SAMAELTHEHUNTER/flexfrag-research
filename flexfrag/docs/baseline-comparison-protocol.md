# Frozen baseline integration protocol v1

This gate advances proposal section 4-2, item 8: reproducible comparisons under
explicit baseline semantics. It freezes six existing synthetic integration
fixtures and runs each supported adapter alongside the same six controls on
exactly the same complete scenario. It does not turn these fixtures into a
research benchmark or establish physical scheduler performance.

## Why three separate comparison domains

The currently verified adapters do not share a complete executable domain.
Changing a scenario separately for each policy would change the experiment.
Dropping configuration alternatives to make FGD run on the Sia queue would
remove Sia's GPU-type choice. Replacing Sia's two-type cluster with Synergy's
single server would remove the heterogeneous resource decision. Neither is
allowed in this protocol.

| Current adapter | Cluster and configuration domain | Decision evidence already collected | Common-runner adaptation |
| --- | --- | --- | --- |
| `fgd_fifo_adapter` | Full-capacity devices, one GPU type per node; one fixed configuration/job; same-node placement; CPU/GPU demand history, host-memory feasibility filter | Eight native score/device cases and frozen 2000-case grid (536 native helper calls; 1464 precondition cases) | FIFO/backfill admission, deterministic node ties, shared progress; no full Kubernetes scheduler parity |
| `synergy_tune_adapter` | One server, two identical full GPUs, eight CPU equivalents, explicit memory-ledger scale; single-GPU jobs; preferred/proportional configurations and supplied rates | Native allocation/progress fixtures and 476-case grid | FIFO, bounded resource decisions, deferral at unsafe boundaries, shared continuous progress rather than native round accounting |
| `sia_rigid_adapter` | Two GPU types, four GPUs/node, capacities (4,4)/(8,4), proportional CPU/memory, fixed 1/4/8-GPU jobs; exactly two configurations/job; at most three eligible jobs | Eight original rigid MIP snapshots with exhaustive optimum checks and retained-port reconciliation | Flat 30-second damping regime, safe-point locks, deterministic placement, shared progress; no adaptive-job/full-trace parity |

Sia and Synergy require incompatible cluster shapes. FGD's one-configuration
contract excludes the alternative-configuration fixtures. These facts concern
our present bounded adapters, not the general capabilities of the published
systems. Adapter names must remain visible in tables and captions.

The FGD fixture is a work-accounting smoke queue, not a workload demonstrating
fragmentation-score advantage. Likewise the other fixtures establish integration
behavior, not representative scheduling improvements. Stronger workload coverage
is a separate gate.

## Frozen execution matrix

`setup/baseline-protocol.lock.json` fixes the raw bytes of each input YAML, the
entire `flexfrag/src/**/*.py` tree digest and the upstream source-lock bytes.
The source digest is SHA256 of sorted lines `relative_path file_sha256\n`, with
paths relative to `flexfrag/src/`. No timestamp or machine path enters that hash.
There is no automatic source/fixture re-freeze. A changed input requires review
and a new protocol version before new results are combined with old results.
This is consistency checking, not cryptographic authorship authentication.

| Domain | Full and truncated fixture stems | Required policies on each identical scenario |
| --- | --- | --- |
| FGD placement wrapper | `fixed-work-queue`, `fixed-work-queue-truncated` | fifo, reference, bounded, milp, best_fit, noop, fgd_fifo_adapter |
| Synergy resource wrapper | `synergy-fixed-work-queue`, `synergy-fixed-work-queue-truncated` | fifo, reference, bounded, milp, best_fit, noop, synergy_tune_adapter |
| Sia rigid wrapper | `sia-rigid-fixed-work-queue`, `sia-rigid-fixed-work-queue-truncated` | fifo, reference, bounded, milp, best_fit, noop, sia_rigid_adapter |

That is 42 required policy executions. The two other adapters are probed on
each fixture, producing 12 explicitly expected exclusions. The current Synergy
and Sia exclusions are missing explicit adapter settings; the FGD exclusions
are multiple job configurations. These are configuration-contract checks, not
native performance failures or proof of the complete unsupported domain.
The structural incompatibilities are explained above. Unexpected acceptance,
a different exclusion error or a required-policy/solver failure aborts the run;
no failed required policy is silently removed from a table.

The control `best_fit` is the documented small packing heuristic; this protocol
does not verify its equivalence to a published Best-Fit scheduler. `reference`
and `milp` solve the common supplied objective in their existing formulations;
passing this suite does not establish a general objective bound or scalability.

## Shared inputs and accounting

Every policy in a comparison receives the same cluster, arrivals, step budgets,
configuration alternatives, batches, supplied throughput rates, history, horizon
and common objective settings. Full and truncated scenarios remain separate.
No policy-specific rate scaling, horizon, arrival filtering or future-data fitting
is permitted. Existing settings and weights are frozen integration choices;
they have not been independently tuned or validated for a paper.

All jobs preserve effective global batch. Learning goodput stays null; physical
throughput is not renamed learning goodput. The shared engine tracks samples
and optimizer steps, with zero declared transition delays in this protocol.
The runner checks initial processed + newly observed + remaining = target work.
NoOp checks no-service behavior. Completed-only JCT differences remain null when
completed job IDs differ; compare completion counts and remaining work alongside
any JCT. Do not rank policies by completed-only JCT across different cohorts.

A successful run writes six separate comparison JSON files and one `report.json`
with scenario/source/lock/output hashes, runtime package versions, included
policies, exclusions and scope flags. There is deliberately no overall ranking,
pooled speedup or cross-domain average. Scheduler timing measurements in these
small reports describe that local execution only; they are not latency guarantees
or a publishable runtime study. The source lock is checked; previously collected
native evidence is not revalidated by this command.

## Run and failure recovery

From `flexfrag/`, with the existing main virtual environment active:

```bash
python -m flexfrag.cli.run_baseline_protocol ../setup/baseline-protocol.lock.json --output-dir ../results/baseline-protocol-001
```

No dependency installation, native child environment, upstream fetch or GPU run
is required. All hash and scenario checks precede output-directory creation.
The output directory must be new. After a later execution failure, partial files
remain for diagnosis and no final report is written; use a new run directory
after fixing the cause. Do not delete prior evidence or reapply the patch.
Successful file hashes identify retained outputs; scheduler runtime fields need
not be byte-identical across repeats.

## What the next research gate requires

This protocol settles integration reproducibility and domain disclosure only.
Before performance claims, freeze an independent workload design for each
comparison question: fragmentation placement versus FGD, CPU/memory tuning
versus Synergy, heterogeneous type/count choices versus Sia. Keep within-domain
inputs identical and explain when domains differ. Broaden an adapter only with
new native or independent decision evidence, not by silently relaxing guards.

Keep tuning traces/weights separate from evaluation traces and performance
holdouts. Previously inspected holdouts cannot be reused as fresh blind tests.
The recorded CPU quota interpolation error has not established useful transfer
accuracy; do not generate missing rates from it as validated predictions.
Real rate catalogs need explicit workload, batch, topology, CPU quota, memory,
sharing and source evidence; distributed or cross-GPU rates cannot be inferred
from the laptop's single-GPU measurements. Predeclare repetitions, uncertainty,
load/resource/arrival variations and ablations before collecting those results.

Learning-goodput evaluation still needs measured statistical efficiency or a
stated synthetic model; Kubernetes execution, real checkpoint/rescaling costs,
heterogeneous physical checks, topology and broader interference remain open.
Before new WSL GPU measurements, repeat the independent host/guest RAW-clock
qualification. Neither the old clock evidence nor these synthetic comparisons
certifies physical timing. No multi-node hardware is assumed available.
