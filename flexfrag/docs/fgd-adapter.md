# Constrained FGD placement adapter in the fixed-work runner

The explicit policy name is `fgd_fifo_adapter`. It combines a Python port of the
reviewed ATC23 CPU/GPU score helper with a declared FIFO/backfill wrapper. It is
not named native FGD because it does not execute the Kubernetes scheduler.

## Supported behavior

- One fixed GPU configuration per evaluation job and historical demand.
- One partial GPU, or multiple whole GPUs placed atomically on one node.
- A single GPU type within each node; different nodes may have different types.
- Full device capacities of 1000 milli-GPU, retaining the original device order.
- Fixed-work mode and preserved effective batches, with declared configuration
  throughput. Learning goodput stays null.
- Existing running allocations are preserved. Pending jobs are processed by
  arrival timestamp then job ID; a younger job may backfill when an older one
  cannot fit. Resources are updated after every admission.

The native score helper receives aggregate CPU demand per pod. The adapter maps
that to configuration CPU per replica multiplied by replica count. Historical
demand weights are normalized into probabilities. Their explicit projection is
CPU demand, GPU amount/count and GPU type; batch, throughput and host-memory
fields do not enter the native fragmentation score.

Host RAM remains a mandatory FlexFrag feasibility filter for current placements.
This is a wrapper constraint, not an FGD memory-sensitive performance model.
Nonzero VRAM requests and placement-dependent timing/rack profiles are rejected.
CPU-only jobs/history, shared-GPU multi-replica configurations, mixed GPU types
within one node and reduced device capacities are also rejected. There is no
multi-node gang fallback: a job that cannot fit atomically on one node stays
pending even when enough GPUs exist across several nodes.

Transition costs, migration, preemption, pair-interference models, custom pending
fairness thresholds and moving historical-demand windows are not supported.
The wrapper does not implement elastic configuration choice. In particular, the
quota calibration scenario with both quota-1 and quota-4 alternatives is not an
accepted FGD workload; selecting one alternative would require a separately
declared experimental decision rather than a silent conversion.

## Score and tie semantics

`policies/fgd_score.py` mirrors the native fragmentation categories and their
accumulation order for the supported GPU requests. It computes the native integer
sigmoid score and keeps the first GPU index when integer scores tie. The wrapper
uses node ID order for inter-node score ties. This deterministic node tie rule is
a FlexFrag choice and is not claimed to match Kubernetes tie-breaking.

The wrapper does not optimize the existing unified objective; that is the point
of retaining it as a distinct placement baseline. Existing reference/bounded/MILP
policies retain their own objectives. The native FGD score and FlexFrag's reported
fragmentation metric are distinct quantities and must not be relabelled as each
other. Every final allocation still passes the common resource validator.

Decision diagnostics retain the upstream commit, score-port source SHA256,
CPU/GPU history projection, host-memory filter, tie rule and nonpreemptive scope.
The source attribution and Apache-2.0 license are in `third_party/fgd-NOTICE.txt`
and `third_party/fgd-LICENSE.txt`.

## Check against your native evidence

From `flexfrag/`, after applying and checking the patch:

```bash
python -m flexfrag.cli.check_fgd_parity \
  ../results/native-fgd-fixture-001 \
  --fixture ../setup/native-fgd/flexfrag_native_fixture_test.go \
  --output ../results/fgd-adapter-001/parity.json
```

This checks the successful native run's commit/compiler/source audits, fixture
bytes and retained log hashes, reconstructs the native observations, and compares
Python score, GPU indices and initial fragmentation for all eight recorded cases.
It does not rerun or recompile Go. The parity report links the native report and
Python source hashes. These are consistency checks, not cryptographic proof that
an independently supplied report is authentic.

A successful result means parity on these eight component cases. The report
keeps `full_scheduler_parity_verified` and `ready_for_paper_comparison` false.
Different distributions, larger clusters, all score ties and the complete
Kubernetes scheduling/filtering/binding pipeline are not certified by these cases.

## Shared-work integration checks

```bash
python -m flexfrag.cli.compare \
  examples/fixed-work-queue.yaml \
  examples/fixed-work-queue-truncated.yaml \
  --policies fifo fgd_fifo_adapter reference bounded milp best_fit noop \
  --output ../results/fgd-adapter-001/comparison.json
```

The new policy is opt-in. Existing CLI defaults and `--policy all` keep their
previous policy set, so unsupported old scenarios are not silently reinterpreted.

| Synthetic workload | Finished jobs | Processed samples | Remaining samples |
| --- | ---: | ---: | ---: |
| Three-job queue to t=20 | 3 | 544 | 0 |
| Same queue to t=12 | 1 | 384 | 160 |
| NoOp, either horizon | 0 | 0 | 544 |

Tests also check mapping of normalized device IDs, preservation of a running
allocation, input immutability, host-memory rejection, same-node gang atomicity,
node-ID tie handling, weighted/type-specific fragmentation and explicit rejection
of unsupported inputs. These are synthetic correctness checks; equal completion
results are not evidence of scheduler superiority. Shared-GPU rates here are
assumptions supplied by the scenario, not measured RTX4050 co-location results.

## Remaining research gates

Before reporting an end-to-end FGD comparison, broaden native decision parity to
independent states/distributions and declare the experimental restrictions and
wrapper differences. Verify the common workload/resource envelope and transition
rules across all compared policies. Then evaluate independently selected traces,
with unfinished work and completed-cohort JCT reported together. The original CPU
quota holdout, uncertain physical clocks and fixed-memory calibration limits
remain unchanged. Synergy and Sia adapters still require their own native checks.

The separate [frozen native grid](fgd-native-grid.md) now adds 2000 deterministic
component cases, including 536 eligible helper calls. This extends the eight-case
coverage described above while retaining the same adaptation and research limits.
