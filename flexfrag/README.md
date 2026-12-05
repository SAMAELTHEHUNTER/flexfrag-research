# FlexFrag Simulator

FlexFrag is an independent research simulator for unified deep-learning workload
scheduling across heterogeneous GPU clusters.

The project combines concepts from:

- Sia: heterogeneous GPU configurations and goodput-aware scheduling
- Synergy: CPU and memory sensitivity and resource tuning
- FGD: GPU placement and fragmentation-aware scheduling

The upstream repositories remain pinned and unmodified. FlexFrag uses normalized
contracts and adapters instead of directly merging their source code.

For a single CUDA pilot with verified cgroup CPU bandwidth and charged
host-memory ceilings, see [cgroup training profiling](docs/cgroup-training-profiling.md).
This is separate from the earlier affinity-only campaign.

For throughput-only, batch-preserving simulation experiments, see
[explicit fixed-work evaluation](docs/fixed-work-evaluation.md) and
`examples/tiny-fixed-work.yaml`. Learning goodput remains separately labelled.

## Planned capabilities

- Heterogeneous GPU types and placement configurations
- CPU, memory, and GPU resource demands
- Goodput and training-progress models
- GPU fragmentation costs
- Interference and uncertainty models
- Fairness, migration costs, and allocation hysteresis
- Small-scale MILP reference solver
- Scalable online heuristic
- Baseline and ablation comparisons

## Project layout

- `src/flexfrag/contracts`: normalized domain models and validation
- `src/flexfrag/adapters`: Sia, Synergy, and FGD input adapters
- `src/flexfrag/simulator`: event-driven simulation engine
- `src/flexfrag/policies`: scheduling policies and baselines
- `src/flexfrag/metrics`: evaluation metrics
- `src/flexfrag/cli`: command-line interface
- `schemas`: serialized schema definitions
- `tests`: unit and integration tests

## Development environment

FlexFrag uses Python 3.10 in a pinned Docker environment.

```bash
docker build --pull=false -t flexfrag/core:0.1.0 .
docker run --rm flexfrag/core:0.1.0 pytest
```

## Run a small comparison

The `tiny-gpu` scenario checks the fixed-horizon experiment pipeline. The
`heterogeneous-two-jobs` scenario compares the exhaustive reference policy,
FIFO with backfilling, a defined Best-Fit packing heuristic, and the NoOp
sanity baseline on the same two submitted jobs. From the repository root:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace/flexfrag-research" \
  -w /workspace/flexfrag-research/flexfrag \
  flexfrag/core:0.1.0 \
  bash -lc 'PYTHONPATH=src python -m flexfrag.cli.experiment \
    examples/heterogeneous-two-jobs.yaml \
    --output-dir /workspace/flexfrag-research/results/two-jobs'
```

Each JSON file contains the validated scenario inputs, final simulation state,
boundary history, time-weighted resource and estimated-goodput metrics,
completed-job times, and initial and final fragmentation metrics. The NoOp
policy is a sanity baseline; it intentionally does not schedule pending jobs.
These examples use supplied performance estimates, not measured GPU profiles,
and do not establish a research performance improvement.

For a self-contained comparison over several scenarios and policies, run:

```bash
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -v "$PWD:/workspace/flexfrag-research" \
  -w /workspace/flexfrag-research/flexfrag \
  flexfrag/core:0.1.0 \
  bash -lc 'PYTHONPATH=src python -m flexfrag.cli.compare \
    examples/tiny-gpu.yaml examples/heterogeneous-two-jobs.yaml \
    --policies reference bounded fifo best_fit noop \
    --baseline fifo \
    --output /workspace/flexfrag-research/results/comparison.json'
```

The JSON keeps each validated scenario and complete policy result together.
It reports policy-minus-baseline deltas within each scenario and never pools
different workloads into an unexplained average. Mean job completion time
is compared only if both policies completed the same nonempty set of jobs.
Scheduler runtime is measured wall time, so repeated runs are needed to
interpret its variability. These supplied-rate examples are pipeline checks.

### Compare normalized job traces

`flexfrag.cli.compare_trace` accepts two **separate** UTF-8 JSONL files: a
historical demand partition and an evaluation partition. Each nonempty line
is a complete `JobSpec` JSON object, including `job_id`, `application`,
`submission_time_s`, `total_steps`, and at least one configuration with
resource requirements and predicted throughput and goodput. Records must be
ordered by submission time and IDs must be unique within and across files.
The historical jobs determine fragmentation demand; only the evaluation
jobs are submitted to the simulator. The output retains both partitions in
the validated scenario alongside all policy results.

Use a validated scenario YAML as the cluster and objective template, with
`submissions: []`, no initial jobs, no job-specific observations, and a
nonempty `demands` field (which the trace loader replaces with historical
demand). Its horizon must include every evaluation arrival. For example:

```bash
PYTHONPATH=src python -m flexfrag.cli.compare_trace \
  path/to/template.yaml \
  --history path/to/historical-jobs.jsonl \
  --evaluation path/to/evaluation-jobs.jsonl \
  --history-source independent-training-trace \
  --policies fifo reference bounded noop \
  --baseline fifo \
  --output results/trace-comparison.json
```

This is a normalized input format, not a parser for native Sia, Synergy, or
FGD traces. The adapter rejects missing configuration data and does not
invent rates, attest measurement provenance, or establish that the two
input partitions are statistically independent. Select those partitions
before fitting or tuning on an evaluation workload.

To summarize an explicitly chosen set of repeated scenarios from a
`flexfrag.cli.compare` JSON result, use:

```bash
PYTHONPATH=src python -m flexfrag.cli.replicates \
  results/comparison.json \
  --scenario-ids repeat-1 repeat-2 repeat-3 \
  --output results/repeat-spread.json
```

The repeats must share the cluster, initial time, horizon and policy settings.
The report gives the mean, sample standard deviation and range of each
policy-minus-baseline difference. A metric missing for any repeat, including
JCT when completed cohorts differ, is omitted for the whole group. Label only
genuinely comparable, separately collected workloads as repeats. These are
descriptive sample statistics, not confidence intervals or evidence of
physical measurements.

`--policy best_fit` keeps running placements, admits pending jobs in submission
order with backfilling, then prefers decisions with less free GPU capacity on
the devices used by newly admitted jobs. Remaining node CPU and memory break
ties. It enumerates feasible decisions and is intended only for small
scenarios. This defined heuristic needs comparison against the particular
published Best-Fit baseline chosen for the physical evaluation.

### Supplying exact configuration observations

An experiment scenario can include `profiles` at its top level. Each entry
names a submitted job, one of that job's configurations, a source run or
dataset, and rates observed for that exact configuration:

```yaml
profiles:
  - observation_id: run-1
    source: measured-gpu-run
    job_id: job-1
    configuration_id: three-quarters
    throughput_steps_per_second: 2.0
    goodput_samples_per_second: 64.0
  - observation_id: run-2
    source: measured-gpu-run
    job_id: job-1
    configuration_id: three-quarters
    throughput_steps_per_second: 4.0
    goodput_samples_per_second: 128.0
```

For a profiled submitted job, every configuration needs an observation.
FlexFrag uses the arithmetic mean of the supplied rates and records the
observation count and sources in each resulting configuration. With two or
more observations, it also records the minimum and maximum observed goodput.
These are sample extremes, not statistical confidence intervals. It does not
interpolate unmeasured GPU shares or CPU and memory settings, or verify that
a source was measured on physical hardware. Keep measurement sources separate
from evaluation traces.

For an exact-configuration holdout check, keep separate observations in a
JSONL file (one `ConfigurationObservation` object per line, with the fields
shown above). Do not include those observations in the scenario's `profiles`.
Run:

```bash
PYTHONPATH=src python -m flexfrag.cli.validate_profiles \
  path/to/profiled-scenario.yaml \
  --job-id job-1 \
  --holdout path/to/held-out-profiles.jsonl \
  --output results/configuration-holdout.json
```

The report gives the training mean, each held-out rate, and mean absolute
throughput and goodput errors, averaging equally over holdout observations.
Training must cover every supplied configuration of the selected job; the
holdout may cover a subset. Reused observation IDs and unknown
configurations are rejected. Separate IDs do not prove that the runs came
from independent measurement campaigns. No unmeasured configuration is
predicted by this check.

### Collecting physical training throughput

`python -m flexfrag.cli.profile_training` runs optional CUDA ResNet18/CIFAR-10
training with logical CPU affinity, warmup and synchronized end-to-end timing.
It records raw throughput and environment metadata. Goodput remains unknown
until statistical efficiency is established. It does not export guessed rates
into scenarios or modify scheduling. See `docs/pytorch-profiling.md` for the
first runnable GPU command, resource-control limitations and repeat protocol.
PyTorch is optional and is not added to the core simulator dependencies.

For controlled CPU studies, use `--cpus 0,2,4,6` instead of `--cpu-count` to
select explicit logical IDs according to the recorded topology. Longer windows
can cross dataset epochs with persistent workers. An optional
`--minimum-elapsed-s 30` rejects too-short runs without changing their fixed
sample count. See the profiling protocol for the predeclared CPU split and pilot.

`python -m flexfrag.cli.profile_campaign plan` creates the paired 12-run CPU
schedule without starting training. Its separate `run` command executes fresh
processes with per-run GPU telemetry and logs, rejects changed source/controls
and retains failed attempts. See `docs/profile-campaign.md`; actual campaign
results and model accuracy must still be measured and analyzed.

### Predicting unmeasured CPU allocations

The CPU slice of Proposal(10), section 4-2(2), is available as a separate
diagnostic before scheduler integration. `fit_cpu_profile_model(job, training)`
uses supplied training observations at selected CPU allocations. It averages
repeats at each resource setting and linearly interpolates throughput and
goodput separately between the nearest measured CPU points. It does not read
the candidate configurations' supplied performance predictions. All other
declared resource settings must match: GPU type, replica count, GPU share and
memory, host memory, batch/accumulation and rack constraint. It never
extrapolates CPU or interpolates any of those other dimensions.

Use observations with sufficient fixed host memory and comparable training,
hardware, placement and sharing conditions. The code cannot verify those
experimental conditions or that a sharing mode actually exists. Configurations
with opaque attributes or placement/rack-specific rate overrides are rejected
by this initial model rather than silently discarding their execution context.
It is a simple initial estimator, not a reproduction of Synergy's full
optimistic profiler, a GPU scaling model or calibrated uncertainty.

For a configuration-disjoint check, supply the candidate `JobSpec` as JSON,
training observations as JSONL, and a separate holdout JSONL file:

```bash
PYTHONPATH=src python -m flexfrag.cli.validate_cpu_profiles \
  examples/cpu-profile-transfer/job.json \
  --training examples/cpu-profile-transfer/training.jsonl \
  --holdout examples/cpu-profile-transfer/holdout.jsonl \
  --output results/cpu-profile-transfer.json
```

Unlike scenario `profiles`, this diagnostic permits partial training coverage.
It does not change the complete-coverage requirement of the existing exact
calibrator or any scheduler behavior. Renaming a training configuration does
not make it a valid holdout: overlap in the declared resource settings is
rejected along with duplicate/reused observation IDs. Predictions do not see
holdout rates. Distinct resources and IDs do not certify independent data
collection.

The report retains unsupported observations with reasons, reports observation
coverage, and compares absolute errors with a nearest-measured-CPU baseline
on exactly the same supported observations. Equal CPU-distance ties select the
lower CPU point. Errors are averaged over observations, not configurations;
when none are supported, mean errors are `null`, not zero. The included
synthetic example has 50% coverage: its in-range point gives throughput MAE
0.5 steps/s and goodput MAE 8 useful samples/s, while an out-of-range CPU
allocation is unsupported. These numbers only check the pipeline.

See `docs/cpu-profile-model.md` for the proposal connection, limitations and
the next measurement milestone. Kubernetes/PyTorch execution and physical
evaluation remain required work; RL remains optional and later.

For measured rack-span performance, add `rack_span_observations` with an
observation ID, source, submitted job and configuration IDs, `distinct_racks`,
and aggregate throughput and goodput. Repeated observations of the same
configuration and rack count are averaged. The measured rate applies to
feasible placements with that rack count; spans without observations use the
supplied configuration estimate. Missing rack IDs count as separate unknown
racks. The rack-count grouping assumes comparable network behavior within
each group. It does not measure slowest-worker or collective latency, and
source labels do not verify physical measurements.

```yaml
rack_span_observations:
  - observation_id: rack-run-1
    source: measured-multi-node-run
    job_id: job-1
    configuration_id: two-replicas
    distinct_racks: 2
    throughput_steps_per_second: 3.0
    goodput_samples_per_second: 96.0
```

`validate_rack_span_rates_against_holdout(job, training, holdout)` calibrates
from one set of `RackSpanObservation` records, then reports absolute
throughput and goodput errors on records with distinct IDs for the same job,
configuration and rack count. Holdout spans without a training match fail
validation. This checks repeat measurements of a rack count; it cannot
establish whether those rates transfer to different node placements without
placement-identifying measurements.

Set `node_ids` on each rack-span observation to record one node per replica.
The scenario checks that those nodes exist and match the declared rack count.
`validate_rack_span_transfer_against_holdout(cluster, job, training, holdout)`
requires identified placements and rejects holdout placements that duplicate
a training placement, even when replica order differs. It reports error for
the same configuration and rack count across different node placements.
The split and measurement provenance remain the experimenter's responsibility;
synthetic tests are not evidence of accuracy on a physical network.

### Supplied synchronized-step timings

`distributed_step_observations` records an exact `job_id`, `configuration_id`
and one `(node_id, gpu_device_id)` target per replica. Supply positive
`worker_step_s` values, nonnegative `collective_s`, measured
`useful_samples_per_step`, an observation ID and source. For each supplied
run, the synchronized worker time is the slowest worker. Repeated runs on
the same device placement are averaged before calculating
`throughput = 1 / (mean_slowest_worker_s + mean_collective_s)` and
`goodput = mean_useful_samples_per_step * throughput`.

The scenario checks that the complete gang fits the selected devices and
that useful samples do not exceed the configuration's global batch size.
An exact placement timing takes precedence over a rack-count rate; placements
without exact timing use the previously supplied rack-count or configuration
rate. The additive timing formula assumes compute and collective portions
do not overlap. Supply measured portions that follow this definition; this
package does not collect them or validate their physical provenance.

`validate_distributed_timing_against_holdout(job, cluster, training, holdout)`
calibrates those timings from training runs and compares their predicted
throughput and goodput against separately supplied `PlacementRateObservation`
measurements on the same exact node/GPU placement. It requires distinct
observation IDs and reports absolute errors per holdout record and their
means. It does not validate whether the measurement sources are genuinely
independent, or establish accuracy without real runs.

For measured same-device sharing, `gpu_pair_observations` accepts exact
ordered job/configuration pairs (the first job ID sorts before the second),
GPU type, a source ID, and each job's observed throughput and goodput. The
scenario validator checks that both configurations exist and that at least
one device in the scenario cluster can fit the pair's GPU share, GPU memory,
node CPU and node memory. `summarize_gpu_pair_observations` averages repeated
measurements of the exact pair while retaining their source names. These
observations provide rates when exactly two single-replica jobs with matching
IDs and configurations are training on the same GPU. The simulator uses those
rates for progress, completion boundaries and estimated goodput; the reference,
bounded and MILP policies use them in their horizon scores. A transition end
or job completion changes the active pair and its effective rates. Explicit
per-job observed runtime rates take precedence. Missing pair observations,
groups of more than two jobs and multi-replica sharing retain the supplied
allocation predictions; there is no interpolation or physical measurement
in the example scenarios.

### Estimating fragmentation demand from prior arrivals

For a trace-based comparison, replace the scenario's explicit `demands`
with `historical_demand_source` and `historical_demand_jobs`. The latter
uses the same `JobSpec` format as submitted jobs:

```yaml
historical_demand_source: training-trace-1
historical_demand_jobs:
  - job_id: earlier-job
    application: training
    submission_time_s: 0.0
    total_steps: 100
    configurations:
      - configuration_id: half-gpu
        gpu_type: a100
        replicas: 1
        gpu_milli_per_replica: 500
        cpu_millicores_per_replica: 1000
        memory_mib_per_replica: 1024
        global_batch_size: 32
        local_batch_size: 32
        predicted_throughput_steps_per_second: 1.0
        predicted_goodput_samples_per_second: 32.0
```

Each historical arrival gets equal weight. All its valid configurations
remain alternatives for one demand; an arrival is counted once. The
historical jobs do not enter the simulation. Their IDs must differ from
the evaluation jobs' IDs, and the scenario stores the source name for
provenance. Supply training data collected independently of the evaluation
trace; distinct IDs alone cannot establish that separation. Explicit
`demands` remain available for controlled synthetic experiments. A scenario
accepts exactly one of these demand sources, and all compared policies use
the same resolved demand sample.

For a small held-out check, call
`validate_fragmentation_against_holdout(states, training_jobs, holdout_jobs)`.
It scores the same historical demand sample on each validated cluster state
and tries to place each held-out GPU job independently, without preemption.
The result records the predicted unusable GPU share, the fraction of jobs
that cannot be placed, and Pearson correlation across snapshots when both
series vary. Snapshots with no free GPU have an undefined fragmentation
ratio and are excluded from that correlation, though their failures remain
in the output. CPU and memory scarcity can also cause placement failure, so
this is an association diagnostic rather than proof that fragmentation caused
a rejection. Use separate real training and evaluation traces for an
empirical claim; the included tests use synthetic cluster states.

Set `recent_demand_window_s` to a positive number of seconds to let the
reference, bounded and small MILP policies estimate fragmentation demand
from jobs submitted within the trailing window at each scheduling round.
Each admitted job contributes one equal-weight demand with its configuration
alternatives. When the window has no arrivals, the policy uses the scenario's
fixed explicit or historical demand sample. Future submissions are not
visible to the scheduler. The `initial_fragmentation` and
`final_fragmentation` experiment fields still use the fixed baseline sample
for comparable reported metrics; a policy's objective can change with its
online sample. This is an opt-in causal estimate, not a calibrated predictor
of future arrivals.

For a small state, `compare_pareto_pruning(state, demands, parameters)`
enumerates and scores decisions with all configurations and with the
bounded scheduler's like-configuration Pareto rule. It reports both search
sizes and the loss in the complete objective. This is a diagnostic for
pruning accuracy, not a guarantee that the bounded scheduler finds either
optimum. A configuration using more GPU can have slightly lower goodput but
leave a less harmful free GPU share for the future demand; the supplied
synthetic test shows that ordinary resource/goodput dominance can remove
the full-objective winner. Use `max_decisions` on small states and evaluate
pruning on held-out real workloads before relying on it for performance.

### GPU memory capacity

`gpu_memory_mib_per_replica` is an optional configuration request. When it
is supplied, placement validation and feasibility searches reserve that
amount on each selected GPU device, including across jobs sharing a device.
The default of zero preserves older scenarios whose GPU memory demand is
unknown; it must not be interpreted as a measured zero-memory requirement.
This capacity check does not model MIG partition geometry or runtime memory
peaks.

### Gang placement rack constraint

Set `max_distinct_racks` on a job configuration to limit how many racks its
replicas may span. Placement validation and the exact feasibility search both
enforce it. Nodes with no `rack_id` are conservatively treated as belonging
to separate unknown racks. The default `null` imposes no rack limit.
This is a topology compatibility constraint; it does not estimate network
latency, collective overhead or the slowest worker's throughput.

### Pending-time metrics

Every experiment result includes `pending_times`, measured from the initial
snapshot through the experiment horizon. It records each admitted job's time
in the pending state, including intervals after preemption and time still
pending at the horizon. It reports the mean and interpolated p99 across all
admitted jobs. Waiting before the initial snapshot is excluded, and the
metric does not estimate how much longer unfinished jobs would wait.

### Scheduler decision time

`scheduler_runtime` measures wall time spent inside each successful
`policy.schedule` call, with total, mean, p99, and maximum durations.
Experiment-end boundaries and failed decisions do not add calls. These
measurements vary with hardware and system load; compare policies using
repeated runs on the same host. This instrumentation does not impose an
online decision-time budget.

### Bounded candidate scheduler

Use `--policy bounded` to run an additional, limited search on the same
scenario. The policy considers complete gang placements and can reconfigure
one running job when admitting a pending job. It also revisits running jobs
after resources become free. Optional scenario fields
`bounded_max_placement_probes` (default 256),
`bounded_max_objective_evaluations` (default 64), and
`bounded_max_placements_per_configuration` (default 2) cap its candidate
search, with `bounded_max_decision_time_s` (default 1 second) checked between
evaluations. The exact fragmentation scorer cannot be interrupted, so the
time cutoff is best effort, not a strict scheduling deadline. Within the
same GPU type, replica count and global batch size, it prunes configurations
dominated in goodput, throughput, resource demand,
uncertainty and interference sensitivity. The active configuration is always
retained because moving away from it has a cost. Each decision records its
placement probes, objective evaluations and pruned configuration count in
`diagnostics`.

Set `bounded_profile_guided_candidates: true` to select a smaller set of
existing configurations when **every** configuration of a job has an exact
profile observation. Within each GPU type and global batch size, the selector
keeps the smallest GPU level, the first level reaching 95% of the highest
measured goodput, the measured peak, and one intermediate GPU level by
default. It preserves every CPU/memory variant at a selected GPU level and
the current running configuration. Tune the explicit
`bounded_saturation_fraction` and `bounded_max_intermediate_levels` fields
for a controlled sensitivity study. Unprofiled jobs retain all supplied
configurations, and partial profile coverage is rejected. This opt-in mode
does not apply the separate Pareto rule to its selected candidates; it does
not interpolate rates or establish that excluded configurations are inferior
under the full fragmentation-aware objective.

### Batch-preserving rescaling contract

Set `preserve_effective_batch: true` on a job when its supplied
configurations must preserve the same global batch across replica and
gradient-accumulation changes. Validation requires each configuration's
declared `global_batch_size` to equal
`local_batch_size * replicas * (accumulation_steps + 1)`, and all its
configurations to declare the same global batch. Here
`accumulation_steps: 0` means one microbatch per optimizer step; `1` means
two. The flag defaults to `false` for existing scenarios. This validates
configuration metadata; actual iteration-safe rescaling, optimizer state,
and sample processing order require an executor and remain future work.

For direct simulator runs, a job with this flag also requires an explicit
`SafeIterationEvent` before changing or preempting its running allocation.
The event carries `job_id` and the integer `completed_steps` reported at
its simulation timestamp. The engine checks that count against its progress,
then makes the signal valid only at that timestamp. Exhaustive and bounded
policies retain the allocation until a matching signal arrives; applying an
unsafe decision directly raises `DecisionValidationError`. These events
represent externally attested safe points. The simulator cannot verify that
a real trainer has checkpointed optimizer state or preserved sample order.

With `max_pending_wait_s`, the engine schedules a pending-wait boundary and
the policy gives priority to serving overdue jobs. It can preempt one running
allocation to make room. `bounded_min_residence_s` (default 0) delays
reconfiguration of a running job after its last transition and avoids
reconfiguration while an earlier transition is still in progress. It does
not prevent deadline preemption. These limited candidates and the best-effort
time cutoff do not prove starvation freedom; a job may require multiple
preemptions or exhaust the search budget. The exact small-instance
fragmentation scorer also has no large-cluster runtime guarantee. Compare
decision times and outcomes against the exhaustive reference with repeated
trials before drawing performance claims.

Set `bounded_require_observed_upgrade_gain: true` to restrict a solo change
of a running job's configuration to cases where both configurations have at
least two profile observations and the candidate's minimum observed goodput
exceeds the current configuration's maximum. Missing or overlapping ranges
keep the current configuration. This conservative option does not filter joint
admissions, overdue-job actions or placement changes within one configuration;
it does not establish a statistically calibrated confidence guarantee.

The scheduling objective also accepts `pending_wait_weight` (default 0) and
`pending_wait_reference_s` (default 1) under `objective_parameters`. For each
pending job admitted by a decision, it adds the job's fairness weight times
the seconds since its most recent submission or preemption, divided by the
reference and multiplied by the pending-wait weight. A zero weight preserves
the previous objective. This is a tunable reward for serving current wait,
not a starvation guarantee. The bounded policy still gives priority to
retaining running jobs until its separate overdue threshold permits
preemption. Tune the weight on different workloads from those used for final
evaluation.

### Small-instance MILP reference

Run `--policy milp` to solve a binary model with PuLP/CBC on a small scenario.
It uses one binary variable for each job configuration and complete gang
placement and another for each enumerated feasible joint decision. The latter
allows the current non-additive fragmentation score to enter the model
exactly. Explicit constraints enforce one option per job, node CPU/memory,
per-device GPU share/memory and an optional simultaneous migration cap.
`milp_max_decisions` (default 1000) and
`milp_max_simultaneous_migrations` (optional) are scenario fields. The
objective is exact **for the current simulator objective and enumerated
decisions**. It is not an independent scalability benchmark: generating
complete decisions can itself be exponential, and the current objective
includes exact observed pair rates when they are supplied; a broader
interference model and calibrated fairness debt remain proposal work.
The CLI's `all` option omits this potentially expensive reference; request
it explicitly with `--policy milp`.

For a small admitted `SimulationState`, call
`compare_bounded_to_oracle(state, demands, objective_parameters)` from
`flexfrag.experiments` to record the bounded decision, the MILP decision,
their values under the same objective, the absolute gap, and both search
counts. `max_decisions` (default 1000) limits exhaustive enumeration;
exceeding it raises an error instead of reporting a partial oracle. This
comparison uses the bounded policy without extra residence or overdue-wait
restrictions. It measures one scheduling state, so it does not establish a
cluster-scale runtime or whole-run performance bound.

### Objective sensitivity and ablation

Run a one-factor sweep with the same workload, arrivals and observation
horizon at each setting:

```bash
PYTHONPATH=src python -m flexfrag.cli.sensitivity examples/tiny-gpu.yaml \
  --policy reference --weight fragmentation_weight \
  --value 0 --value 0.5 --value 2 \
  --output results/tiny-gpu-fragmentation-sweep.json
```

The command accepts `reference`, `bounded` and `milp` and can vary
`fragmentation_weight`, `transition_weight` or `pending_wait_weight`.
Setting a weight to zero disables that objective term. The JSON records
the original coefficients and each complete simulation result. Repeating a
deterministic synthetic scenario does not provide independent samples or a
confidence interval. Tune coefficients on workloads separate from the final
evaluation and report variability from measured or trace-driven repeats.

Completed affinity campaigns can be audited without CUDA using
`python -m flexfrag.cli.analyze_profile_campaign CAMPAIGN_DIR --output REPORT.json`.
See [campaign-analysis.md](docs/campaign-analysis.md) for input integrity checks,
training-only interpolation, the nearest-CPU baseline and clock diagnostics.
This throughput-only diagnostic preserves unknown goodput and does not interpret
logical CPU affinity as a quota or update scheduler predictions.

Before further physical profiling, run the read-only clock diagnostic:
`python -m flexfrag.cli.probe_clocks --samples 31 --interval-s 1 --output ../results/diagnostics/wsl-clocks-001.json`.
New training/telemetry records use shared monotonic boundaries and clock-domain
identity; old campaign data are preserved. See
[shared-clock-timing.md](docs/shared-clock-timing.md) for archive compatibility,
probe interpretation and the required WSL verification.

New physical collection uses Linux `CLOCK_MONOTONIC_RAW` as the shared training/
telemetry reference after a Windows/WSL consistency check. Archived UTC/performance-
counter formats remain supported; missing RAW never silently falls back.
See [raw-clock-timing.md](docs/raw-clock-timing.md) before a fresh RAW GPU pilot.

The reviewed RTX4050 quota evidence can be imported with source verification and
a preserved training/holdout split; see [quota campaign import](docs/quota-campaign-import.md).
The generated solo replay is a calibration illustration, not scheduler validation.

Multi-job fixed-work reports now reconcile per-job progress, remaining work and
integrated throughput; see [fixed-work accounting](docs/fixed-work-accounting.md).

Pinned Sia/FGD/Synergy sources can be fetched and checked without running their
code; see [upstream baseline source audit](docs/upstream-baseline-audit.md).
A passed source audit does not establish native decision parity.

A native Go overlay fixture checks eight hand-computed FGD score/device cases;
see [native FGD fixture](docs/native-fgd-fixture.md). Full scheduler execution
and FlexFrag adapter parity remain separate gates.

An opt-in `fgd_fifo_adapter` now joins the fixed-work runner with explicit rigid,
same-node constraints; see [FGD placement adapter](docs/fgd-adapter.md). Its eight
component cases can be checked against retained native evidence.

A frozen [2000-case native FGD grid](docs/fgd-native-grid.md) extends component
coverage across CPU/GPU boundaries, types and historical distributions without
changing the score port or claiming full scheduler parity.

A [native Synergy allocation/progress fixture](docs/native-synergy-fixture.md)
executes original Cluster/Job methods under declared compatibility controls,
including fair-share fallback, peer reallocation and integer round accounting.
It is separate from full scheduler execution and a future FlexFrag adapter.

Retained Synergy observations can now be reconciled with an independent bounded
[round-progress port and adaptation contract](docs/synergy-progress-contract.md).
Its checks distinguish native integer-round accounting from shared continuous
fixed-work completion; resource-allocation adapter parity remains open.

A [bounded Synergy allocation port and native grid](docs/synergy-allocation-grid.md)
now computes direct, own-fair and peer-fair resource choices from state and
checks them against retained oracles plus a frozen 476-case native matrix.
Common-runner policy integration and full scheduler parity remain separate gates.

The opt-in [Synergy TUNE adapter](docs/synergy-tune-adapter.md) now maps bounded
resource choices to explicit configurations/rates in the shared fixed-work
engine. Full/truncated queue fixtures check sample conservation and JCT; unsafe
resident changes are deferred until an attested iteration boundary.

A [native Sia fixed-batch fixture](docs/native-sia-fixed-batch.md) now checks the
original goodput/speedup components in a separate pinned Python environment.
It exposes effective-batch rounding and the need for statistical-efficiency
information; native optimization and a Sia comparison adapter remain open.

A [native Sia rigid MIP fixture](docs/native-sia-rigid-mip.md) now executes the
original optimizer, CBC backend and placement conversion on eight small synthetic
snapshots. Exhaustive objective/capacity checks handle optimal ties explicitly;
full traces, adaptive jobs and a common Sia adapter remain separate gates.

The opt-in [bounded Sia rigid adapter](docs/sia-rigid-adapter.md) now connects
native-checked GPU-type decisions to explicit fixed-batch configurations/rates.
Shared full/truncated queues and attested migration tests check work/JCT; adaptive
jobs, general native parity and physical benchmark readiness remain open.

The [frozen baseline integration protocol](docs/baseline-comparison-protocol.md)
runs six unchanged synthetic queues in three explicit adapter domains. It records
42 required policy executions, expected exclusions and input/source hashes,
without pooling domains into an overall scheduler ranking. Physical research
benchmark readiness remains a separate gate.
