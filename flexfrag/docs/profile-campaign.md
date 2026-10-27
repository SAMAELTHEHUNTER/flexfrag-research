# Paired CPU throughput campaign with GPU telemetry

This continuation starts from the profiler implementation confirmed at pushed
commit `4dc15d2`. It automates the measurement protocol for Proposal(10), section
4-2(2), before evaluating CPU throughput interpolation on held-out settings.
This is an initial single-workload calibration study, not final thesis evaluation.
The full heterogeneous scheduler, Kubernetes/PyTorch Distributed executor,
statistical learning progress and multi-node measurements remain required.

## Frozen design

The plan pairs seeds 0, 1 and 2 across all four CPU masks. Within each seed block,
the four points are shuffled with a separate order RNG (default seed 1729).
Masks `0` and `0,2,4,6` are training endpoints. Masks `0,2` and `0,2,4` are held-out
intermediate points. Roles are fixed before rates are inspected. Three repeats
give 12 fresh Python processes, with no concurrency between training runs.

Every run uses batch 32, two workers, 500 warmup steps, 5000 measured steps,
FP32, the existing fixed optimizer/augmentation and a minimum elapsed time of
30 seconds. Warmup is longer than the earlier pilot, so that pilot is not pooled
with this campaign. Cooldown is a fixed 30 seconds between runs; it is not a
test of equal temperature or thermal stationarity. The plan does not optimize
any setting based on holdout errors or claim that these CPU masks are globally
optimal. CPU affinity remains different from a millicore quota or reservation.

## Recorded evidence

`plan.json` retains the exact run order, roles, seeds, common controls, source
hashes and Git revision. Training reports and stdout/stderr logs are separate
per-run artifacts. `execution.json` records plan/report hashes, progress and
failure/completion status. A failed or interrupted attempt is retained and
cannot be silently resumed or overwritten. Do not delete inconvenient runs,
select only favorable repeats, or combine attempts under different plans.
Installed distribution versions are captured in the plan and checked before
each run; a package update requires a new plan. This snapshot is provenance,
not a portable solver lock or proof of unchanged driver behavior.

Telemetry queries physical GPU 0 for index, name, temperature, power, SM clock
and utilization. CSV values and errors are retained as JSONL with UTC query
start/end timestamps; unavailable fields remain unavailable. Temperature and
SM clock must be numeric in preflight and every recorded sample. If they are
missing or a query fails, the attempt fails rather than silently losing required
thermal context. Other fields such as power may remain `N/A`.

The collector's Linux sampling thread is pinned to logical CPU 14, outside the
experimental masks, and each nvidia-smi subprocess inherits that thread's mask.
The campaign main thread retains its original mask, so training subprocesses
can select their planned CPU IDs. This does not remove driver/query overhead
or establish host isolation. Sampling occurs approximately once a second plus
query latency, not at an exact frequency. Queries have a five-second timeout.
It covers loader/model startup, warmup and training until the child exits.
Each training report now records approximate UTC boundaries corresponding to
its two monotonic timing reads, allowing selection of the measured portion.
Wall-clock corrections or query jitter limit temporal alignment.

This telemetry is diagnostic: an absent dip in sampled clock does not prove
the absence of throttling, and temperature/utilization snapshots are not
averages. Keep power settings, laptop charging/cooling, WSL memory and external
load consistent. Inspect all traces and run-order trends before interpreting
CPU effects. A thermal/order imbalance can invalidate the comparison even when
the software reports a completed campaign. If the common duration is too short
or the protocol changes, retain that attempt and create a newly identified
complete campaign. No automatic thermal retuning or performance selection occurs.

## Commands and checkpoint rules

Apply and check the code first. A preview plan can be made without Torch, CUDA
or nvidia-smi. Actual execution requires a clean Git checkout matching the plan
revision and source hashes; commit the code before generating the final plan.
Results must be outside tracked source (the root `results/` tree is ignored).
Do not edit source or the plan while a campaign is running. Use the normal WSL
GPU environment, with no CUDA_VISIBLE_DEVICES remapping except physical `0`.
The CIFAR-10 data must already be downloaded. Planning performs no training.

From the inner `flexfrag` directory, create the final plan after committing:

```bash
python -m flexfrag.cli.profile_campaign plan \
  --campaign-id rtx4050-cpu-campaign-001 \
  --data-root ~/datasets/cifar10 \
  --output-dir ../results/campaigns/rtx4050-cpu-campaign-001
```

Review that file, then execute it once:

```bash
python -m flexfrag.cli.profile_campaign run \
  ../results/campaigns/rtx4050-cpu-campaign-001/plan.json
```

The runner checks revision, source hashes, CPU availability and CUDA mapping
before every run. It records telemetry preflight before starting any training.
It verifies each raw report's identity, CPU mask, seed, workers, FP32 setting,
step/sample counts, minimum duration, throughput arithmetic and source identity.
Torch/CUDA/cuDNN/Python and GPU characteristics must remain the same across the
run set. Failures stop the remaining schedule and preserve existing artifacts.
No GPU clock, voltage or power setting is changed by these commands.

The campaign does not merge reports into exact configuration observations,
fit on holdout rates, infer statistical efficiency, impute goodput or establish
confidence intervals. Distinct IDs and paired seeds do not prove independent
physical samples. Next inspect throughput spread, source/control comparability
and thermal traces, then perform provenance-aware throughput-only validation.
Final tuning and evaluation workload separation remains part of the proposal.

## Verification scope

Tests exercise plan determinism and roles, invalid schedules, command settings,
report mismatch/arithmetic, source/CPU guards, unsupported telemetry, JSONL
recording, exclusive attempts, failed preflight and complete/failed orchestration
using fake subprocesses. These are plumbing checks, not GPU campaign results.
Actual telemetry availability and the first full campaign must be verified on
the user's RTX 4050. The authoring environment has no CUDA device.

Local authoring checks on 27 October 2026 passed: 554 tests (31 new cases),
Ruff clean and mypy clean across 130 files, using Python 3.10.14 and the
unchanged core/dev pins. Patch whitespace, application to a fresh copy of the
prior profiler implementation and equality with tested changed files were
also checked. No real GPU campaign, commit or push was performed here.

NVIDIA query reference: https://docs.nvidia.com/deploy/nvidia-smi/index.html

## Shared-clock continuation after f220442

Future plans use `perf_counter_ns_v1`, with monotonic training/query boundaries,
boot/time-namespace identity and an additional source hash. UTC is retained for
labels and diagnostics. Old plans are not reusable after this source change.
Run the clock-only probe and inspect its evidence before a fresh physical
campaign; see [shared-clock-timing.md](shared-clock-timing.md). Historical campaign
002 and its old analysis remain unchanged and must not be pooled with new data.

New plans after the RAW-reference continuation use `monotonic_raw_ns_v1`.
A new RAW GPU pilot must qualify collection before another full campaign;
existing plans/rates must not be reused or pooled. See `raw-clock-timing.md`.
