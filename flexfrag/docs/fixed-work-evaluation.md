# Explicit fixed-work evaluation

This continuation of verified revision `6a77dee` addresses the measurement-to-
simulator mismatch identified in `FlexFrag_WSL_Verification_2026-11-17.md`.
It advances the proposal's reproducible evaluation and simulator prerequisites.
It does not replace the learning-goodput track or validate a scheduler's
physical performance.

## Reproduced trigger and resulting behavior

On the supplied source, the batch-preserving tiny-GPU fixture completed ten
steps at one step/s under FIFO. Giving its configuration zero learning-goodput
credit caused reference, bounded and MILP to leave it unfinished at 20 s.
With a positive fragmentation penalty, that is consistent with the old
objective preferring idleness; it is not proof of an optimizer arithmetic bug.
Unknown statistical efficiency must not be encoded as zero credit or as a
copied throughput value in a learning-goodput field.

The new explicit `fixed_work` mode derives a separately labelled reward from
aggregate training throughput and the actual effective global batch. The toy
fixture supplies 32 samples/step, ten steps and one step/s. FIFO, reference,
bounded, MILP and the existing Best-Fit packing heuristic now complete exactly
320 samples in ten execution seconds with learning-goodput metrics null.
NoOp remains a zero-work control. These are synthetic acceptance checks.

## Mode contract and units

Set both `initial_state.evaluation_mode` and
`objective_parameters.evaluation_mode` to `fixed_work`. They must agree.
The default for both remains `learning_goodput`; existing numeric scenarios
retain their objective semantics, including zero numeric credit when supplied.
There is no automatic mode switch based on whether a rate is null or zero.

Every evaluated fixed-work job, including future submissions, must declare
`preserve_effective_batch: true`. All its configurations must satisfy:

```
effective batch = local batch × replicas × (accumulation_steps + 1)
effective batch = declared global batch = one constant per job
physical progress unit = optimizer steps
fixed-work reward rate = effective batch × effective aggregate steps/s
```

The zero-based accumulation convention is the existing contract. The case
with target batch 320 and 24 replicas at local batch 14 executes batch 336
and is rejected. This checks the normalized input; a real Sia adapter must
still derive these values from actual placement and accumulation. Fixed batch
alone does not demonstrate equivalent final learning accuracy.

Configuration and allocation predicted learning goodput can now be null.
Exact pair-rate contracts also permit null learning goodput for throughput-only
pair estimates. Legacy learning-goodput scheduling rounds reject missing
required goodput estimates explicitly. Finite throughput remains required;
zero throughput produces no progress or fixed-work credit.

Fixed-work normalization uses the positive, finite
`fixed_work_reference_samples_per_second`. A learning-goodput normalization
field is rejected in that mode, and conversely. Reward and fragmentation,
transition and waiting-cost coefficients remain explicit. A change of objective
units is not evidence that previously tuned numeric weights remain suitable.
The tiny acceptance case keeps its declared penalties and uses reference 32
samples/s. Arbitrarily large penalties can still make idleness optimal.

## Common rate path and constraints

The reward uses the same final throughput as progression: configured/allocation
rates, placement or rack estimates where supplied, exact pair interference,
and observed-throughput overrides. Transition time earns no physical progress
or fixed-work credit. Horizon scoring caps credit at remaining work; pair
scoring integrates across transition/completion boundaries and rate changes.
Existing resource, gang-placement, batch-preserving safe-iteration and transition
rules remain enforced. The new mode is preserved through admission, state
updates, scheduling rounds and optimizer scoring adapters.

The configuration Pareto comparison and profile-guided saturation selection
use the active reward. The bounded observed-upgrade guard uses throughput
repeat ranges in fixed-work mode, with the existing minimum-repeat and strict
nonoverlap rule. Missing applicable ranges reject an unsupported upgrade.
Pruning remains heuristic for the complete objective, not an optimality proof.

## Reporting

Results, snapshots and time-weighted metrics identify the evaluation mode.
`estimated_processed_samples_per_second` and `estimated_processed_samples`
report unweighted physical sample processing. In fixed-work mode the learning-
goodput fields are null, including paired deltas and replicate summaries.
Reference objective components use `weighted_fixed_work_samples_per_second`;
no throughput reward is written under the learning-goodput component name.
Missing processed-sample fields in older serialized learning-goodput reports
remain unknown when loaded, rather than being fabricated as zero.

Completion cohort rules are unchanged. JCT deltas require the same nonempty
completed cohort; unfinished jobs are retained in final state. A fixed horizon
with different completed cohorts must not be presented as a matched mean-JCT
comparison. Resource reservation ratios are not measured hardware utilization.

## Dedicated throughput-only profile inputs

`FixedWorkObservation` has observation/job/configuration IDs, a source and a
finite aggregate step rate. `fixed_work_profiles` in an experiment scenario
calibrates submitted jobs with these observations. If any configuration is
calibrated, every configuration of that job needs observations. Duplicate IDs,
unknown jobs/configurations and mixing legacy configuration/topology observation
inputs into this fixed-work calibration path are rejected.

Calibration retains source and observation IDs, count and throughput min/max;
it leaves predicted learning goodput null and removes stale learning-goodput
range attributes. Repeat ranges are descriptive, not confidence intervals.
The caller must supply the calibration partition and correctly match the
resource domain. This is not yet a raw CUDA-report/CPU-quota archive importer.
It does not infer a rate for an unmeasured resource configuration, convert CPU
bandwidth into exclusive ownership, or validate the current linear CPU model.

Rack-span/distributed observation ingestion remains the legacy typed path;
fixed-work configuration calibration does not silently combine those sources.
Existing explicitly supplied placement-rate data can still affect physical
throughput. Any new topology observations require their own provenance and
independent validation.

## Verification and example

On CPython 3.10.22 with the repository's pinned core/dev versions:

- 666 tests pass: 634 existing cases plus 32 new fixed-work cases.
- Ruff passes; strict mypy passes across 143 source/test files.
- The original zero-credit behavior was reproduced before editing.
- JSON contract schemas were regenerated to match nullable rates and mode fields.
- The updated CLI comparison reproduces the 320-sample acceptance result.

The new cases cover null credit, zero/missing throughput, required normalization
and mode agreement, batch preservation and 320→336 rejection, physical reward
ranking, both candidate-selection paths, throughput-range upgrade guards,
observed rates, blocked transitions, pair-interference/completion boundaries,
profile provenance/coverage and cohort/replicate reporting. These checks are
code evidence and synthetic fixtures, not a physical performance experiment.

```bash
python -m flexfrag.cli.compare examples/tiny-fixed-work.yaml \
  --policies fifo reference bounded milp best_fit noop \
  --output ../results/fixed-work-smoke-001/comparison.json
```

## Next steps

1. Verify and commit this change on the user's checkout.
2. Add a provenance-aware raw quota-profile bridge, keeping calibration and
   evaluation observations distinct and preserving exact domain controls.
3. Complete FGD/Sia/Synergy adapter parity under common work semantics; the new
   batch fixture alone is not upstream Sia parity or a published baseline result.
4. Keep campaign 001's predeclared linear holdout MAPE (11.217%) visible. A model
   revised after looking at those holdouts needs fresh independent validation.
5. Recheck current-host Windows/WSL RAW clock agreement before more GPU data.
   No rate correction or new GPU collection is part of this software change.

The final goal remains joint configuration and placement. Learning efficiency,
other workloads/GPU types, sharing/scaling, transition calibration, trace
validation and unavailable physical cluster evidence remain separate tasks.
RL remains optional after a validated core, as in the proposal.
