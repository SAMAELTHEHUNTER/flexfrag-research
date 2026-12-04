# Fixed-work accounting before baseline integration

The thesis evaluation needs a common definition of work across all scheduling
policies. This step adds per-job conservation checks before published baseline
adapters are connected. It does not implement Sia, FGD or Synergy, and does not
establish parity with those systems.

## What the report counts

A new `ExperimentResult.fixed_work_accounting` field records every evaluation job
present at the observation horizon, including unfinished jobs. For each job it
contains status, target steps, initial/final completed steps, remaining steps,
effective batch and samples processed during this observation interval.

For a batch-preserving job with batch B, initial progress I, final progress F,
and target T:

- Initial processed samples: I × B.
- Newly processed samples: (F − I) × B.
- Remaining samples: (T − F) × B.
- Target samples: T × B.

Progress must be monotone and bounded. Completed jobs cannot retain work.
Aggregate totals must agree with their per-job rows. The runner independently
reconciles newly processed samples with the integral of reported sample throughput
(relative tolerance 1e-8, absolute tolerance 1e-6 samples). A discrepancy raises an
error instead of returning an apparently valid result. Waiting and transition
intervals contribute no training progress. Earlier checkpoint progress is not
counted again. Different jobs may use different preserved batch sizes.

The accounting denominator is all evaluation jobs admitted by the horizon.
Historical fragmentation-demand jobs are excluded. Target work is the declared
training-step budget; it is not convergence or a target accuracy measurement.
Host memory remains a reservation/cap in the scheduling model.

`job_completions` still reports JCT only for jobs completed within the recorded
experiment. Unfinished jobs have no fabricated completion time. Existing paired
JCT differences remain null when completed-job cohorts differ. A completed-only
mean must be read together with unfinished counts and remaining work; it is not
the average completion time of the entire workload. Accounting counts use final
statuses, so a job already completed in an initial snapshot is included there
but is not a new completion event in `job_completions`.

Learning-goodput mode leaves this new field null. Older serialized results load
with the field null, which means unavailable, not zero. Learning-goodput fields
remain null in fixed-work mode. No statistical efficiency is inferred.

## Independently calculable queue

Both new examples use one full GPU and a synthetic rate of one step per second.
Each job preserves batch 32. Job a arrives at time 0 with 10 steps; b arrives at
2 with 4 steps; c arrives at 10 with 3 steps. At time 10, a finishes and c arrives
at the same boundary. Total target work is (10 + 4 + 3) × 32 = 544 samples.

With the declared configurations and objective, FIFO, reference, bounded, MILP
and Best-Fit produce the following checkable queue:

| Job | Arrival | Completion | JCT | Observed pending time through t=20 |
| --- | ---: | ---: | ---: | ---: |
| a | 0 | 10 | 10 | 0 |
| b | 2 | 14 | 12 | 8 |
| c | 10 | 17 | 7 | 4 |

| Observation horizon | Finished jobs | Newly processed samples | Remaining samples |
| --- | ---: | ---: | ---: |
| 20 seconds | 3 | 544 | 0 |
| 12 seconds | 1 | 384 | 160 |
| NoOp, either horizon | 0 | 0 | 544 |

At 12 seconds, b has completed two steps and c has completed none. The
completed-only mean JCT is 10, while two jobs remain unfinished. This illustrates
why completion count and remaining work must accompany that mean. Identical
results on these fixtures establish accounting behavior, not a policy advantage.

Run from `flexfrag/`:

```bash
python -m flexfrag.cli.compare \
  examples/fixed-work-queue.yaml \
  examples/fixed-work-queue-truncated.yaml \
  --policies fifo reference bounded milp best_fit noop \
  --output ../results/fixed-work-accounting-001/comparison.json
```

Tests also cover initial checkpoint progress, different per-job batch sizes,
transition delay, an empty workload, old-report compatibility, invalid work
conservation and separation of historical trace jobs from evaluation jobs.

## Next research gate

These are synthetic contract checks. The already imported quota calibration
remains a separate measured-data replay, with its original holdout and clock
limitations. Published baseline adapters still need pinned upstream versions,
explicit mappings for work units, batch rounding, arrival timestamps, resource
budgets, unsupported actions and a hand-checkable decision fixture. They must
pass the same work/accounting checks before comparative results are reported.
Sia learning-goodput optimization cannot be claimed from throughput-only data.
New physical measurements still require current-session host/RAW clock checks.
