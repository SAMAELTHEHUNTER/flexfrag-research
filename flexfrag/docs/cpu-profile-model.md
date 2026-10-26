# CPU performance model continuation

This step implements a bounded part of the profiling requirement in
Proposal(7) and Proposal(10), section 4-2(2). It estimates rates for CPU
allocations not directly measured, using a few measured CPU points while
keeping all other declared resource settings fixed. The final thesis target
remains joint configuration and gang placement scheduling, followed by a
Kubernetes/PyTorch prototype and physical plus trace-driven evaluation.

## Checkpoint and scope

The starting point is the user-confirmed pushed commit `2e75f4c`, which added
exact-configuration repeat holdouts. The local source for this step is the
previously verified source plus precisely that patch; the user's commit
output confirmed the same eight files and 606 insertions/two deletions. The
live remote was not read and no commit or push was made in this environment.

| Proposal requirement | Contribution of this step | Still required |
| --- | --- | --- |
| A few CPU measurements at sufficient fixed memory | Mean training anchors and interpolation across CPU allocations | Physical measurement collection and proof that memory is sufficient |
| Lightweight performance estimation | Piecewise linear interpolation of throughput and useful progress separately | Validation of approximation error and profiling overhead on real jobs |
| Predict other configurations | Estimates unmeasured CPU points within the observed range | GPU, replica, memory and batch generalization; incremental model updates |
| Honest validation | Configuration/resource-disjoint split, no holdout fitting, explicit coverage and common-cohort nearest-CPU baseline | Independent campaigns, separate tuning/final tests and calibrated uncertainty |
| Useful model for online candidate generation | Typed model and prediction API with anchor provenance | Integrate only after measured accuracy/coverage and decision criteria are established |

Linear interpolation is an implementation choice for the proposal's initial
lightweight estimator, not a formula prescribed by the proposal or a claim of
reproducing Synergy. No trained neural model or RL is added in this step.

## Behavior

`fit_cpu_profile_model(job, training)` fits only the supplied observations.
They identify configurations from one `JobSpec`; candidate prediction fields
are ignored. Repeated observations, including resource-equivalent aliases,
are pooled by exact resource setting. This avoids treating an alias as a
second CPU support point. The model averages observations equally and records
their IDs and source labels in each anchor.

For a target CPU request, the model uses the two adjacent measured CPU points
in the matching resource domain. Each rate is the convex weighted average of
its two training means. A target exactly at a measured setting returns its
training mean. Nearest-CPU baseline ties choose the lower allocation. The
statistical efficiency of training is not inferred from CPU throughput, and
goodput is not automatically set to throughput times batch size.

GPU type, replica count, GPU share and memory, host memory, global/local batch,
accumulation and maximum rack span must be unchanged. Predictions outside the
observed CPU range or without a bracket are unsupported. CPU-only requests,
opaque per-configuration attributes and placement/rack-specific rate overrides
are unsupported by this initial model. This prevents it from flattening richer
execution contexts into a resource-only estimate.

The inputs do not identify exact devices or prove sufficient memory,
comparable placement, executable GPU sharing, unchanged training conditions or
independent physical collection. These are measurement protocol obligations.
Interpolation at one fixed observed share never establishes scaling to another
share. Keeping a rack limit fixed does not validate physical communication.
Multi-replica resource descriptions can be grouped, but no new distributed
timing model is inferred or validated here.

`validate_cpu_profiles_against_holdout` checks that observation IDs are unique
and disjoint and that holdout resource settings do not occur in training,
even under different configuration names or supplied predictions. All unknown
configuration references and wrong-job records fail validation. Renamed IDs
cannot establish either resource separation or collection independence.

Unsupported records remain in the report, with reason codes and coverage
denominators. Their rates are not guessed. Interpolation and nearest-CPU
baseline errors use the same supported holdout cohort. Mean errors average
observations equally, so users should also inspect per-observation errors and
CPU coverage. No supported observations means `null` mean errors, not perfect
accuracy. Coverage and errors are descriptive; no confidence interval or
accuracy threshold is claimed.

The `JobSpec` input is deliberately separate from an `ExperimentScenario`:
the existing scenario exact-profile calibrator still requires all candidate
configurations to have observations. This step does not weaken that invariant,
mutate inputs, populate misleading profile counts, replace existing placement
rates or alter scheduling decisions.

## Validation and reproducibility

Run from the inner `flexfrag` directory using the project's Python 3.10
environment. No dependencies, upstream revisions or schemas are changed.

```bash
PYTHONPATH=src pytest -q tests/unit/test_cpu_profile_model.py
PYTHONPATH=src pytest -q
ruff check --no-cache .
mypy --cache-dir /tmp/flexfrag-cpu-mypy
git diff --check
```

The README contains a runnable synthetic example. CPU points 1000 and 3000
millicores have rates (2 steps/s, 48 useful samples/s) and (4, 96).
The 2000-millicore point is predicted as (3, 72); its separate holdout (3.5, 80)
has errors (0.5, 8). A 5000-millicore holdout is unsupported, so observation
coverage is 1/2. These values demonstrate arithmetic and reporting only.

Tests cover local brackets, repeated measurements, order independence,
resource-domain isolation, renamed-configuration leakage, observation reuse,
unknown jobs/configurations, unsupported inputs, coverage and baseline cohorts,
input preservation, unchanged exact-calibration requirements and the CLI.

Local validation on 26 October 2026 completed with 482 passing tests (38 new
CPU-model test cases), Ruff clean and mypy clean across 123 files. The actual
CLI process produced the synthetic rates, errors and 50% coverage described
above. `git diff --check` and application of the final patch to a fresh copy
of the starting source were also checked. Validation used isolated CPython
3.10.14 with the project's pinned direct dependencies; Docker was unavailable
in this environment. No project dependency pins were changed. Applying and
checking this patch on the user's original Docker checkout remains separate
from these local checks, and no new commit or push is claimed.

## Progress and next milestone

Implemented: partial-training CPU model, resource-disjoint validation, CLI,
synthetic fixtures, tests and documentation. Real-data accuracy, profiling
overhead and scheduler performance have not been established.

The next profiling milestone is a PyTorch measurement path for controlled CPU
sensitivity runs with fixed GPU/batch and sufficient memory. It should record
measurement context, timing definitions, resource settings, warmup/measured
steps and observed throughput; useful-progress measurements or statistical
efficiency must be supplied explicitly rather than invented from timing.
Independent intermediate CPU runs will test this estimator and establish
whether interpolation is adequate. GPU and memory models and calibrated
uncertainty follow as parts of the same proposal requirement.

Before enabling model-generated candidates, define an acceptable error/coverage
rule on separate validation data and retain a safe measured-configuration
fallback. Do not tune that rule on the final workload. Continue to preserve
joint scheduling, fairness, measured transition costs, the physical prototype,
named baselines and final evaluation; none is removed by this diagnostic step.
