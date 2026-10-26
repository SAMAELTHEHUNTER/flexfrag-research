# FlexFrag continuation status 26 October 2026

The next prepared milestone, exact-configuration profile holdout validation,
has been integrated and tested against the supplied source export. The joint
configuration and complete gang placement architecture is preserved. This
milestone checks supplied repeat measurements; it does not establish a
predictor for unobserved configurations or physical scheduling improvements.

## Source authority and inspection

- Source export: `FlexFrag_committed_source.zip`. Its Git archive comment is
  `7f6c59046496f8a39aae70356112d6a72db8e11b`, matching supplied `HEAD.txt`.
- Supplied `git-status.txt`: `## main...origin/main`, with no listed changes.
  This describes the user's export checkpoint, not a live remote check.
- Supplied history ends at `7f6c590`, after normalized trace comparison at
  `204e51f` and paired repeat summaries at `7f6c590`.
- The export contains source, tests, schemas, architecture documentation and
  setup manifests. It does not contain Git history, upstream checkouts,
  reproduction directories, physical measurements or evaluation datasets.
- A local Git index was created from the unchanged export solely to generate
  an exact diff. No historical commit was recreated and no commit or push was
  made. GitHub and the original development machine were not inspected.
- Both attached proposals were read through paragraph/table and Office Math
  extraction, including objectives, methodology, evaluation, timeline,
  literature and references. No proposal was edited. This was a content
  review, not a page-by-page visual layout review.
- Proposal(7) remains the historical implementation specification.
  Proposal(10) is provisionally treated as the newer requirements document;
  its optional RL extension is retained without making it a core prerequisite.
  It also clarifies terminology and expands the bibliography from 17 to 22
  entries. Both versions retain Kubernetes, PyTorch Distributed and physical
  heterogeneous multi-node evaluation.
- Inspected implementation evidence includes the README, proposal tracker,
  dependency and Docker configuration, architecture contracts/policy/simulator
  documentation, profile ingestion and validation, objective scoring, scenario
  loading and relevant tests. All supplied tests were executed.

The research question remains whether jointly selecting GPU resources,
CPU/memory, batch and concrete placement improves scheduling over separate or
sequential choices. Goodput is useful training progress, distinct from raw
throughput. Concepts from Sia, Synergy and FGD remain connected through
normalized contracts rather than merged upstream implementations.

## Requirements and evidence

| Requirement | Current implementation evidence | Remaining work |
| --- | --- | --- |
| Heterogeneous resource and gang model | `contracts/`, per-device capacity checks, `policies/placements.py`; contract and feasibility tests pass | Validate executable sharing modes, runtime memory use and real topology |
| Deterministic simulation and transitions | `simulator/`, event/progress/history and transition tests | Measure transition costs and validate against real executions |
| Low-overhead performance model | Exact configuration means in `experiments/profiles.py`; new independent-observation error report in `profile_validation.py`; rack and timing validation | Predict unseen configurations, collect physical profiles and calibrate uncertainty |
| Configuration-aware fragmentation | `metrics/fragmentation.py`, exact gang feasibility and held-out placement diagnostics; tests pass | Independent trace/cluster measurements and scale studies |
| Joint objective and online heuristic | `policies/objective.py`, bounded candidate search, Pareto and pruning diagnostics; tests pass | Broader local improvement, scalable scoring, quality/runtime studies and decision-budget behavior |
| Small exact reference | Enumerative reference and PuLP/CBC MILP; oracle tests pass | Independent compact formulation and scalability assessment |
| Fairness and safe reconfiguration | Pending-wait controls, residence limits, transition blocking and simulator safe-point tests | Starvation guarantees, measured costs and actual trainer checkpoint/state preservation |
| Kubernetes and PyTorch Distributed | No executor or scheduler/controller implementation in supplied export | Implement and evaluate the physical prototype |
| Baselines | FIFO, NoOp, defined Best-Fit, reference and bounded policies | Kubernetes, Sia, Synergy-TUNE, FGD and sequential reproductions/adaptations; establish Best-Fit correspondence |
| Evaluation and statistics | Normalized trace separation, cohort-safe policy comparisons, paired repeat spread and weight sweeps; tests pass | Independent real inputs, separate tuning/test sets, repeat experiments, uncertainty and physical calibration |
| Optional RL | Requirements in Proposal(10); no implementation identified in export | Only after the main heuristic and evaluation; preserve constraints, masking, data splits and fallback |

The implemented objective normalizes a fairness-weighted horizon goodput term,
fragmentation delta and transition delay, and optionally rewards serving current
pending wait. Exact supplied sharing observations can affect effective rates
and goodput scores. The proposal's separate general interference penalty and
calibrated fairness debt are not fully implemented objective components.

## Completed milestone

Before integration, `profile_validation.py`, `cli/validate_profiles.py` and
`test_configuration_profile_holdout.py` were absent. The attached holdout patch
passed `git apply --check` and was applied once. The replicate patch was already
present (its reverse check passed). The trace implementation, CLI and tests
were already present; its old documentation hunks had been changed by later
work, so reversing that entire older patch did not pass. Neither earlier
patch was reapplied.

Changed files:

- `src/flexfrag/experiments/profile_validation.py`: per-observation predictions,
  absolute throughput/goodput errors and observation-weighted mean errors.
- `src/flexfrag/cli/validate_profiles.py`: scenario training profiles plus a
  separate JSONL holdout input and JSON report output.
- `src/flexfrag/experiments/profiles.py`: reject positive goodput at zero
  throughput in exact configuration observations.
- `src/flexfrag/experiments/__init__.py`: public validation exports.
- `tests/unit/test_configuration_profile_holdout.py`: 19 tests, including
  duplicate and reused IDs, empty partitions, wrong jobs, unknown or untrained
  configurations, invalid rates/JSON, per-configuration means, multiple holdout
  runs, input preservation, serialization and CLI behavior.
- `README.md`, `docs/proposal-7-tracker.md` and this progress record.

Training must cover every configuration of a profiled job, preserving the
existing calibration invariant. Holdouts may cover a subset. They do not
contribute to training means. Distinct IDs prevent direct record reuse but do
not certify independent measurement campaigns. No confidence intervals or
unmeasured configuration predictions are produced.

## Executed validation

The environment had no Docker binary. A separate virtual environment used
CPython 3.10.14 and the exact direct project/dev versions from `pyproject.toml`:
Pydantic 2.9.2, PyYAML 6.0.2, PuLP 2.9.0, pytest 8.3.5, pytest-cov 6.0.0,
Ruff 0.9.10 and mypy 1.15.0. Project requirements, Dockerfile and upstream pins
were not changed. Transitive packages were resolved by uv; this is not a claim
that the original Docker image or its entire historical freeze was reproduced.

| Check | Before integration | Final result |
| --- | --- | --- |
| `python -m pytest -q` | 425 passed | 444 passed |
| Focused holdout and profile-ingestion tests | Not applicable | 26 passed |
| `ruff check .` | All checks passed | All checks passed |
| `mypy` | No issues in 116 files | No issues in 119 files |
| `git diff --check` | Not applicable | Passed |
| Actual `python -m flexfrag.cli.validate_profiles` process | Absent | Passed on supplied synthetic smoke fixture |

The synthetic smoke fixture trains throughput on 2 and 4 steps/s and goodput on
64 and 128 useful samples/s. Predictions remain 3 and 96. A separate holdout
with 5 and 160 produces errors of 2 steps/s and 64 useful samples/s. This is a
pipeline check, not a physical experiment or a performance claim.

## Progress categories and continuation point

- Implemented and tested: exact-configuration holdout API/CLI, validation and
  documentation, plus the existing supplied simulator suite.
- Experimentally validated on independent physical data: none established by
  this attachment set or this session.
- Prepared but not applied to the user's original checkout: the final verified
  patch in the continuation bundle. It includes the original holdout patch
  plus additional tests, documentation and this record. Apply only that final
  patch, not both holdout versions.
- Planned next: a low-overhead performance model with configuration-disjoint
  validation, extending beyond repeat observations of already trained settings.

The next single implementation task is to add a predictor interface and a
configuration-disjoint evaluation path before coupling new predictions to
online scheduling. Proposed new paths are
`src/flexfrag/experiments/performance_model.py`,
`src/flexfrag/experiments/configuration_transfer_validation.py` and corresponding
tests. These are proposed files, not existing APIs. Inspect resource feature
contracts and select an explicitly supported prediction domain before choosing
the lightweight model.

Acceptance criteria for that task:

1. No exact configuration may occur in both fitting and held-out partitions;
   renamed IDs alone do not establish separation of resource settings.
2. Fitting and model selection cannot see held-out rates. The current exact
   calibration path and its complete-coverage invariant remain intact.
3. Predictions are finite and physically consistent, preserve throughput and
   useful-progress units, and reject unsupported GPU/sharing/batch domains
   rather than assuming linear scaling.
4. Report coverage and errors alongside a simple declared baseline. Synthetic
   data verifies mechanics; accuracy claims require independently collected
   measured observations with documented provenance.
5. Run focused tests and the existing full pytest/Ruff/mypy/diff checks. Keep
   runtime integration and calibrated uncertainty explicitly separate until
   supported by evidence.

Do not start RL or describe this simulator milestone as completion of the
Kubernetes, trainer execution, named-baseline or physical-evaluation work.
