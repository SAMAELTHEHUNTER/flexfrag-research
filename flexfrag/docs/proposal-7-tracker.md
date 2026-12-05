# Proposal(7) implementation tracker

Source: `Proposal(7).docx`, edited 2026-09-02, section 4-2. This tracker
records implementation evidence and remaining work; a passing simulator test
is not a measured research result. Update it when a milestone is verified.

| Proposal section | Current evidence | Remaining verification or implementation |
| --- | --- | --- |
| 1. Job and heterogeneous cluster model | `contracts/`, allocation validation, gang placement search and per-device GPU memory check; optional maximum distinct rack span consistently limits gang placements and exact feasibility; supplied rack-count rates and exact device-placement worker/collective timing inform predictions; `experiments/topology_validation.py` reports held-out error on repeated rack-count observations and separately identified node placements of the same span | Collect real worker/collective timings, validate the additive synchronized-step assumption and network topology across workloads, executable MIG/MPS sharing modes |
| 2. GPU, CPU and memory profiling | `experiments/profiles.py` ingests exact configuration, rack-count and per-placement synchronized-step observations; `experiments/profile_validation.py` compares exact trained configuration means to separately supplied held-out rates without reusing observation IDs; `experiments/timing_validation.py` compares derived aggregate rates against independently supplied holdout measurements on the same devices; exact two-job single-replica GPU pair observations drive simulator progress, completion, estimated goodput and policy horizon scores at transition/completion boundaries | Collect real per-worker/collective and aggregate holdout runs, test additive timing accuracy, short baseline runs per GPU type, incremental GPU model, optimistic CPU/memory profiling, groups of more than two and multi-replica interference, statistical confidence intervals and real workloads |
| 3. Configuration generation and pruning | `policies/pareto.py` removes like configurations in bounded search; `experiments/pruning.py` exposes full-objective pruning loss; optional bounded profile-guided selection retains supplied measured minimum, near-saturation, peak, intermediate and current configurations without interpolating rates | Generate missing configuration predictions from a validated low-overhead model, assess candidate and pruning accuracy on held-out real jobs, and develop a pruning rule with an explicit objective bound if needed |
| 4. Configuration-aware fragmentation | `metrics/feasibility.py`, `fragmentation.py`, `delta.py` use weighted alternative demands; a separately named historical trace supplies equal-weight arrivals; `experiments/fragmentation_validation.py` compares predicted unusable GPU share with held-out gang placement failures across small snapshots; optional trailing-window arrivals update the reference, bounded and MILP policy objectives without future submissions | Evaluate on independent real traces and cluster states, separate resource-shortage causes, calibrate the recent-arrival window, and test whether the measure predicts allocation failures beyond synthetic cases |
| 5. Optimization and online scheduling | `policies/milp.py` gives an enumerative binary MILP for the current objective with one option per job, capacity/share and migration constraints; `BoundedCandidatePolicy` limits probes and evaluations, prunes like configurations and returns its valid incumbent after a best-effort time cutoff; the objective can reward serving a job's current pending wait and uses supplied exact pair measurements; `experiments/optimality.py` compares one bounded decision to the exhaustive oracle on the same small state | Independent compact MILP formulation, calibrated fairness debt and broader measured interference model; topology scoring; local search beyond one running-job change; hard decision-time guarantee or interruptible scoring; objective gap and runtime studies across independent workloads |
| 6. Fairness, migration and reproducibility | Reference pending-wait threshold; optional normalized reward for serving accumulated current pending wait; bounded policy can preempt one running job for an overdue job and enforce minimum residence before reconfiguration; an optional observed-range guard requires nonoverlapping goodput ranges for solo configuration upgrades; transition delay, boundary history, pending-time and scheduler-runtime metrics; optional job contract requires a fixed effective global batch across supplied configurations; direct simulator events can attest a matching integer-step safe point before changing a running allocation | Validate fairness weight against held-out workloads and demonstrate starvation bounds beyond one preemption/search budget; statistically calibrated uncertainty and joint-decision confidence guard; real trainer safe-point attestation, optimizer and checkpoint state, container/collective costs, and sample processing order during rescaling |
| 7. Kubernetes prototype | No Kubernetes scheduler/controller or PyTorch Distributed executor in this package | Cluster monitor, profile store, candidate generator, gang placement, safe rescaling controller, prediction and decision logging |
| 8. Evaluation and baselines | Fixed-horizon synthetic YAML scenarios; exhaustive/FIFO/NoOp comparisons and a defined small-instance Best-Fit packing heuristic; `experiments/comparison.py` runs selected policies on each shared scenario and reports paired differences without comparing JCT across different completed-job cohorts; `adapters/trace.py` reads complete normalized historical and evaluation job records for the same comparison pipeline, rejecting missing rates and overlapping IDs; `experiments/replicates.py` describes paired mean, sample standard deviation and range for explicitly comparable repeats, leaving missing group metrics unset | Obtain independently partitioned real traces, convert documented upstream fields without guessed performance rates, run held-out trace validation; physical heterogeneous multi-node measurements; Kubernetes scheduler, FGD, Synergy-TUNE, Sia and sequential baselines; verify that the packing heuristic matches the intended published Best-Fit baseline; conduct independent repeat runs and calibrated uncertainty analysis |
| 9. Coefficients, sensitivity and ablation | Explicit normalized goodput, fragmentation, transition and pending-wait parameters; `experiments/sensitivity.py` reruns one fixed scenario at specified values of a single weight, including zero-component ablations; exact supplied pair rates affect goodput | Separate tuning/evaluation workloads, broader interference penalty and ablation, multiple traces, statistical uncertainty and report-ready analysis |

The proposal excludes dynamic tensor/pipeline parallelism, inference
scheduling and data-cache management from its core scope. The tiny scenarios
use supplied rates, so no performance-improvement claim follows from them.

## Fixed-work evaluation continuation after 6a77dee

`evaluation_mode="fixed_work"` adds an explicit throughput-derived sample reward
and its own normalization while retaining null learning goodput. Admission,
progress, objective scoring, Pareto/profile-guided candidates, bounded upgrade
ranges and reporting preserve that mode. Dedicated throughput-only observation
inputs retain IDs/source and require configuration coverage. The 320→336 batch
mismatch is rejected; transition and exact pair-interference checks share the
physical throughput path. The ten-step, batch-32 synthetic fixture completes
320 samples in ten seconds under FIFO/reference/bounded/MILP/Best-Fit.
Code verification: 666 tests, Ruff and mypy (143 files). See
`fixed-work-evaluation.md`. This advances evaluation instrumentation and common
comparison semantics, not raw quota-profile import, upstream adapter parity,
CPU-model accuracy, measured learning goodput or physical scheduler gains.

## Controlled resource execution continuation

`cli/profile_limited_training.py` launches one temporary systemd user service
with CPU bandwidth and host-memory ceilings. `experiments/cgroup_limits.py`
verifies local/ancestor limits before Torch import, worker inheritance and
post-training counters, rejecting OOM or changed limits. Invocation, source
hashes, logs and execution status are retained. User-supplied CPU throttling
and isolated memory-OOM preflights passed. The uploaded integrated CUDA pilot
002 at `e25e7b0` was verified, including RAW timing, source hashes and cgroup
counters. It has no memory-cap/OOM events, but incomplete memory/GPU diagnostics;
the diagnostic additions require pilot 003. See `cgroup-pilot-002-review.md`. This advances item 2 instrumentation, not a validated CPU/memory
performance model. See `cgroup-training-profiling.md`. Affinity-only results
remain a separate domain; goodput and scheduler improvements remain unmeasured.

## CPU model continuation after 2e75f4c

Proposal(10), section 4-2(2), retains the low-overhead CPU/memory profiling
requirement in Proposal(7). `experiments/performance_model.py` now fits a
piecewise linear CPU-rate model from partial exact observations, within fixed
declared GPU, memory, batch and topology-constraint settings.
`experiments/configuration_transfer_validation.py` evaluates resource-disjoint
held-out configurations against a nearest-measured-CPU baseline. It rejects
renamed resource duplicates, reports unsupported coverage and never fits on
held-out rates. `cli/validate_cpu_profiles.py` runs that diagnostic on separate
input files; `examples/cpu-profile-transfer/` contains synthetic smoke inputs.

This advances item 2 (profiling), with a prerequisite for item 3 (predicted
candidates). It is not a completed optimistic profiler, GPU/memory model,
calibrated uncertainty system or scheduler integration. Physical profile
collection, controlled placement/sharing, independent validation, the remaining
online heuristic work, named baselines, Kubernetes/PyTorch and physical
evaluation remain open. See `cpu-profile-model.md` for precise scope.

## Physical profiling continuation after 5cb26bc

`cli/profile_training.py` adds a real CUDA training throughput collector for
ResNet18/CIFAR-10, with fixed batch/worker settings, logical CPU affinity,
spawned worker affinity checks, warmup and CUDA-synchronized wall timing.
`experiments/training_measurement.py` provides independently tested timing and
CPU-selection helpers. Optional GPU runtime pins are separate from core pins.
Reports retain raw rates and environment information; unmeasured goodput is
explicitly null. Affinity is not a CPU quota and host memory is not enforced.
This advances profiling instrumentation, not measured model accuracy or the
Kubernetes/PyTorch Distributed executor. Actual GPU runs, repeat campaigns,
provenance-aware conversion, statistical efficiency, uncertainty and the
remaining proposal obligations are still required. See `pytorch-profiling.md`.

The continuation after `5deb454` adds explicit logical CPU masks to avoid
unintentional SMT-sibling selection, fixed-step windows spanning dataset epochs,
and a minimum elapsed-time rejection guard. The initial WSL CPU split is
predeclared in `pytorch-profiling.md`: one/four guest-reported cores for fitting
and two/three for held-out throughput checks. A pilot must establish the common
duration before collecting comparable repeats. These controls improve the
measurement protocol; they do not establish model accuracy, memory sufficiency,
CPU quota equivalence, general goodput or scheduling performance.

The continuation after `4dc15d2` adds predeclared paired CPU campaigns (12 fresh
processes across three seeds), source/revision guards, per-run logs and GPU
temperature/clock telemetry with timing alignment. Failures stop and are retained;
reports are checked against the plan before completion is recorded. This is
measurement automation for item 2 and repeat infrastructure for item 8. It is
not completed real-data validation, statistical confidence or a performance
improvement. See `profile-campaign.md` for the fixed design and limitations.

## Archived campaign analysis after 29644f0

`cli/analyze_profile_campaign.py` verifies a completed campaign's plan/profile
hashes, source identity, controls and telemetry, then fits only affinity endpoints
1/4 and scores every held-out repeat at 2/3 against a nearest-endpoint baseline.
Unknown goodput remains null and affinity is not converted to CPU quota. This
advances item 2's empirical throughput check and item 8's repeat analysis.
Campaign 002 exposes UTC/monotonic discrepancies and backward UTC telemetry
queries; rates are retained, telemetry alignment is not certified, and no
scheduler improvement or calibrated uncertainty follows. Monotonic telemetry
alignment and clock diagnosis precede further physical profiling. See
`campaign-analysis.md`; the remaining proposal obligations above still apply.

## Shared timing continuation after f220442

Training/query boundaries now retain shared performance-counter readings, UTC,
optional RAW readings and boot/time-namespace identity. A clock-only CLI reports
clock disagreements before further physical work. New-plan analysis uses only
monotonic containment and checks identities/elapsed arithmetic; legacy campaign
002 is retained with its original warnings and rates. This improves measurement
validity for item 2 and auditability for item 8. Actual WSL diagnosis and new GPU
validation are pending; goodput, model generality and the remaining proposal
obligations above are not completed. See `shared-clock-timing.md`.

## RAW reference continuation after a7d680b

The uploaded Windows/WSL clock comparison supports RAW over adjusted monotonic
in that clock-only test. New training/telemetry collection and analysis use RAW
elapsed and containment with explicit no-fallback guards, while both historical
formats remain analyzable from matching archived sources. No old rates are
corrected. This advances measurement validity for item 2; actual RAW GPU pilot
qualification, independent workloads, uncertainty and all remaining physical
scheduler evaluation obligations remain open. See `raw-clock-timing.md`.

## Reviewed quota evidence to fixed-work calibration

- Added a narrow importer for the frozen quota-001 protocol at measurement
  revision `6a77dee`, with artifact/source verification and RAW/UTC reconciliation.
- All twelve observations retain roles and domain provenance. Only quota 1/4
  populate calibration; quota 2/3 remain holdout and are excluded from candidates.
- The supplied archive's original interpolation MAPE remains 11.217322%; no
  post-hoc model change or new performance claim is introduced.
- Solo replay checks the data bridge with nullable learning goodput. It does not
  validate scheduling benefits, memory transfer, co-location or heterogeneous scale.
- Next: baseline adapter parity and multi-job fixed-work accounting, followed by
  fresh independent validation of any revised performance model. Current-session
  host/RAW clock qualification precedes further GPU measurements.

See [quota campaign import](quota-campaign-import.md).

## Multi-job fixed-work accounting before baseline adapters

- Added per-job target/initial/observed/remaining work and final status, including
  unfinished jobs; runner reconciles progress with integrated sample throughput.
- Added independently calculable full and truncated three-job queue fixtures.
  JCT remains completed-only, and paired JCT still requires a matching cohort.
- Checkpoint progress, transition delay and per-job preserved batches are covered.
- This is shared evaluation infrastructure, not upstream Sia/FGD/Synergy parity or
  evidence of scheduler superiority. Next gate: pin and map upstream adapter work
  semantics before running comparative experiments.

See [fixed-work accounting](fixed-work-accounting.md).

## Locked upstream source audit before adapter parity

- Pinned official Sia, FGD ATC23 and Synergy artifacts to full commits and 24
  selected-file SHA256 digests. Added optional exact-commit fetch into fresh
  checkouts and read-only identity/cleanliness/source verification.
- Recorded native semantic differences: Sia goodput/epoch progress and batch
  rounding; FGD placement scoring; Synergy iteration and round accounting.
- Native execution, decision parity and comparison readiness remain explicitly
  false. Existing local policies and quota holdout splits are unchanged.
- Next: a native FGD placement fixture, followed by Synergy allocation/progress
  parity and an explicit Sia fixed-work adaptation decision.

See [upstream baseline audit](upstream-baseline-audit.md).

## Native FGD score/device fixture

- Added a Go overlay test calling the original ATC23 scoring helper directly,
  with eight hand-computed cases and source immutability checks.
- Added a pinned user-local Go installer, offline-vendor native runner, retained
  logs/source hashes and robust parsing of chunked Go JSON output.
- Native score/device evidence is distinct from full Kubernetes execution, a
  FlexFrag adapter, and end-to-end comparative evaluation; those remain unverified.
- Next: a constrained placement adapter checked against native observations,
  followed by common-wrapper multi-job completion checks.

See [native FGD fixture](native-fgd-fixture.md).

## Constrained FGD port and common-runner integration

- Added `fgd_fifo_adapter`: native-score CPU/GPU port plus explicit FIFO/backfill,
  same-node atomic placement and the shared memory/resource feasibility validator.
- Added retained-native-evidence reconciliation for eight score/device cases, with
  source hashes linking the port, native report and decision diagnostics.
- Common full/truncated queue checks conserve work and preserve completed-only
  JCT; unsupported elasticity, VRAM/timing/pair models and transition/fairness
  settings fail explicitly. CLI defaults retain their previous policy set.
- This is a declared constrained adapter, not complete native Kubernetes FGD
  parity or a performance result. Next: independent native state/distribution
  coverage and an explicit shared evaluation protocol; Sia/Synergy remain separate.

See [FGD adapter](fgd-adapter.md).

## Frozen broader native FGD component coverage

- Added protocol `fgd-component-grid-v1`: 2000 inputs fixed and byte-pinned before
  evaluation, across GPU vectors, CPU boundaries, GPU types, request shapes and
  four historical distributions. No score port or wrapper behavior was changed.
- Native/ported results match on all 2000 cases: 536 eligible helper calls and
  1464 ineligible helper-precondition cases; initial/final fragmentation, integer
  scores and GPU IDs are reconciled with retained logs and source hashes.
- This closes the planned broader component regression step, not full Kubernetes
  parity or a performance claim. Next: pinned Synergy allocation/progress native
  fixtures and the separately declared common baseline/workload protocol.

See [frozen native FGD grid](fgd-native-grid.md).

## Native Synergy allocation/progress semantics

- Added `synergy-allocation-progress-v1`: eight synthetic cases and eleven state
  snapshots executing the original pinned Cluster/Job methods. Independent
  oracles cover fair/demand allocation, own/peer fair-share tuning, release,
  integer round flooring and completion clipping.
- Native execution uses isolated Python 3.10/NumPy 2.2.6 with a declared Mapping
  alias and a fail-on-access disabled-NUMA guard. Original method bodies remain
  unchanged; all imported native module bytes are reconciled with the commit,
  and source integrity is checked before and after even on failure.
- This advances baseline semantics in item 8. Synthetic speedup inputs are not
  measured CPU/memory profiles; learning goodput remains null. Full scheduler
  execution, adapter parity and comparison readiness remain unverified.
- Next: an explicit constrained Synergy adapter round/progress contract checked
  against retained native evidence, followed by common-runner accounting;
  Sia's learning-to-fixed-work adaptation and shared evaluation protocol remain
  separate open gates. Broader profiling and physical thesis goals are unchanged.

See [native Synergy fixture](native-synergy-fixture.md).

## Synergy progress mapping before common-runner integration

- Added a bounded immutable progress port, reconciled against all eight retained
  native cases (eleven state / thirteen job snapshots), conditional on explicitly
  declared TUNE branches. Retained fixture/runner/lock, inputs, logs and recorded
  source audits are checked before comparing progress.
- Tests execute the actual shared engine to expose fractional-progress and
  completion-time differences. Native attained round time is not JCT; peer
  speculative rollback must happen during planning, before real progress.
- Declared `synergy-fixed-work-adaptation-v1`: future common comparisons use the
  same continuous engine for every policy, preserved batches and explicit rates;
  synthetic speedup cannot fill missing profiles, and memory conversion is explicit.
- No new compare policy, allocation algorithm, TUNE branch selector or engine
  behavior is added. Allocation/full-scheduler parity, measured goodput and
  paper-comparison readiness remain open. Next: bounded native-checked resource
  decisions, then common-runner conservation/JCT validation.

See [Synergy progress contract](synergy-progress-contract.md).

## State-driven bounded Synergy resource decisions

- Added a one-server/two-whole-GPU allocation component with one GPU per job.
  Direct fit, own proportional fallback and single-peer proportional adjustment
  are computed from free resources; no case-name branch selection is used.
- Reconciled the previous eight hand-computed native cases and added protocol
  `synergy-single-server-allocation-grid-v1`: 476 fixed native cases, 876 state
  snapshots and 1676 job snapshots, with source/runtime/evidence reconciliation.
- Unsupported lifecycle, incremental/multi-GPU/multi-server and native final-exit
  paths fail explicitly. Counts of ported branch choices are diagnostics, not
  instrumented native control-flow parity. Synthetic speedup is not a profile.
- This advances baseline component implementation in item 8. No compare policy
  or progress-engine behavior changes. Next: explicit common configuration/rate
  mapping and common-runner conservation/JCT tests; full native scheduler,
  physical validation, learning goodput and paper-comparison readiness stay open.

See [Synergy allocation grid](synergy-allocation-grid.md).

## Constrained Synergy common-runner integration

- Added opt-in `synergy_tune_adapter` and explicit settings for native-memory
  scaling and per-job preferred configuration IDs. Selected preferred/fair
  resource vectors must map uniquely to supplied same-batch configurations/rates.
- Reuses the unchanged native-checked bounded allocation component; discards its
  speculative progress. The shared engine alone advances work and completion.
  Resident device IDs are kept; unsafe changes defer the entire plan, with no
  fabricated safe point or work rollback.
- Full/truncated synthetic queues conserve 368 target samples and reconcile JCT,
  remaining work and null learning goodput. Direct safe-event reconfiguration and
  independently supplied fair-rate/fractional-progress cases are checked.
- This advances item 8's constrained integration gate. Native lease/full-scheduler
  parity, heterogeneous/physical performance, nonzero transition costs, a shared
  published-baseline protocol and Sia mapping remain open. No scheduler gain is
  inferred from these synthetic checks; comparison CLI defaults are unchanged.

See [Synergy TUNE adapter](synergy-tune-adapter.md).

## Native Sia batch/normalization boundary

- Added thirteen fixed synthetic cases executing original GoodputFunction and
  UncachedSpeedupFunction components in a separate pinned Python 3.10 environment.
  No changes to the GPU environment, source methods or NumPy aliases are needed.
- Independent oracles reconcile batch rounding, accumulation, synthetic throughput,
  efficiency/goodput and normalization. Actual common batch-preserving contracts
  accept seven cases and reject six, including requested 320 versus effective 336.
- A same-throughput/different-statistics contrast demonstrates why raw throughput
  cannot supply measured learning goodput. Model parameters remain explicitly
  synthetic and measured goodput stays null.
- This advances item 8's Sia semantics gate. The original MIP/scheduler, job/epoch
  progress, fixed-work adaptation and shared baseline protocol remain unverified;
  broader profiling/heterogeneous physical evaluation obligations are unchanged.

See [native Sia fixed-batch fixture](native-sia-fixed-batch.md).

## Original Sia rigid optimizer and placement

- Added `sia-rigid-native-mip-v1`: eight frozen snapshots using original public
  SiaPolicy.optimize, original JobInfo/NodeInfo and CVXPY/CBC, with a separate
  fully pinned Python 3.10 environment. Runtime logging/thread/gap overrides are
  explicit; native source methods and solver calls are not replaced.
- Exhaustive enumeration checks all type/unallocated choices, objective values,
  optimum-set membership including ties, per-node GPU capacities, checkpoint
  locks and native previous-allocation updates. Five native module files are
  reconciled with the commit, alongside before/after locked-source audits.
- This advances item 8's native decision gate for rigid snapshots. Whole traces,
  adaptive GPU-count choices, CPU/memory constraints, measured learning goodput,
  common adapter parity and paper-comparison readiness remain unverified.
- Next: an explicit bounded GPU-type decision adaptation and shared-engine
  integration, while preserving the separately required baseline protocol and
  heterogeneous/profile/physical validation work.

See [native Sia rigid MIP](native-sia-rigid-mip.md).

## Bounded Sia rigid common-runner integration

- Added an independent bounded binary rigid decision component and retained-native
  reconciliation across all eight original snapshots, accepting the full optimum
  set when ties occur. Native fixture/oracle/runner sources remain unchanged.
- Added opt-in `sia_rigid_adapter` with two explicitly ordered GPU types, fixed
  per-GPU CPU/memory, one positive supplied configuration/rate per type, preserved
  effective batches, and at most three eligible jobs. Safe-point locks protect
  running jobs; the shared engine alone advances work and transition counters.
- Full/truncated queues conserve 368 target samples (264 observed/104 remaining
  when truncated); checkpointed migration preserves completed work, and two-node
  gang placement is checked. Different completion cohorts retain null paired JCT.
- This advances item 8's constrained integration, not full Sia/adaptive-job parity
  or performance evaluation. The adapter domains still differ; next gate is a
  frozen common baseline/workload protocol and support matrix before combining
  comparative results, alongside broader profiling/heterogeneous physical checks.

See [Sia rigid adapter](sia-rigid-adapter.md).

## Frozen baseline integration comparison protocol

Item 8 now has a source/input-locked execution matrix for six existing synthetic
queues: each bounded upstream adapter and six shared controls receive identical
inputs within its declared domain. A runner retains 42 required policy runs,
12 expected cross-domain contract rejections, separate comparisons, source and
output hashes, shared fixed-work conservation and null learning goodput. A
required-policy error is fatal; mismatched completion cohorts retain null paired
JCT. The current adapter domains have no full common intersection and are never
pooled into one overall ranking. This is integration verification, not independent
trace validation, full native scheduler parity, physical scheduling improvement
or completion of item 8. Next gates are independently designed workload/holdout
protocols and broader evidence-backed rate/adapter coverage before paper claims.
See [baseline comparison protocol](baseline-comparison-protocol.md).
