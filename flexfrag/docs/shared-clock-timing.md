# Shared monotonic timing and a read-only Linux/WSL clock probe

This continuation starts from the user-confirmed clean/pushed commit `f220442`.
It repairs the telemetry alignment method after campaign 002 exposed different
UTC and performance-counter intervals and five backward UTC query intervals.
The old rates are not corrected and the cause of those clock differences is not
assumed. This is measurement validation for Proposal(10), section 4-2(2), before
further GPU/CPU profiling; it is not scheduler optimization or final evaluation.

## What is recorded

Training timing boundaries and both ends of every GPU query now capture
`perf_counter_ns`, `time_ns` (UTC), optional `CLOCK_MONOTONIC_RAW`, and a final
performance-counter read. The final read bounds the sequential clock capture
span; these are not simultaneous readings. UTC ISO labels derive from the same
captured UTC value. Throughput still uses synchronized performance-counter
elapsed time; nanosecond readings are converted to seconds for the existing
measurement helper. Raw clock readings never replace elapsed time automatically.

Both processes retain performance-clock implementation/properties, Linux boot ID
and time-namespace identity. The runner requires available shared-clock identity
before starting GPU work; reports must have matching collector/trainer contexts.
The offline analyzer requires query/trainer identity equality, ordered monotonic
intervals and agreement between training boundaries and reported elapsed time.
It selects only queries entirely contained in the monotonic measurement window,
conservatively accounting for the clock-reading span at each boundary. It never
falls back to UTC selection for new-format data with missing monotonic metadata.

New plans explicitly use timing mode `perf_counter_ns_v1` and hash the new
`experiments/clock_measurement.py` dependency alongside the previous five source
files. Do not reuse a pre-patch plan or pool old and new campaigns. Preview planning
still does not start training or require an available GPU. Actual collection still
requires a clean committed checkout matching the new plan.

These identity and ordering checks establish compatibility for alignment, not
physical-clock calibration, continuous GPU sampling, thermal stationarity,
absence of throttling or host isolation. The compatibility output is named
`monotonic_alignment_validated`; `telemetry_alignment_certified` and
`clock_accuracy_certified` remain false. Sample summaries are still weighted by
sample, not time. WSL, hypervisor, suspend/resume, external load and shared hardware
clock sources can limit interpretation even if the counters agree.

## First run a diagnostic, without CUDA

From the inner package directory in the existing GPU venv:

```bash
python -m flexfrag.cli.probe_clocks \
  --samples 31 --interval-s 1 \
  --output ../results/diagnostics/wsl-clocks-001.json
```

This takes approximately 30 seconds plus execution overhead. It reads clocks,
Linux identity and Git metadata; it does not import Torch, start training, call
nvidia-smi, change clock/NTP/WSL settings or require sudo. Output is exclusive:
use a new filename if a previous diagnostic already exists.

The JSON retains all readings and interval comparisons. Standard output reports
aggregate elapsed values, backward UTC interval count, discrepancy counts and
whether shared identity is available. Sleep requests are not treated as measured
elapsed time. Per-interval diagnostic tolerances are max(0.01s, 1% of the observed
performance-counter interval) plus the two capture spans. These flag disagreement;
they are neither an experimental acceptance rule nor certification of accuracy.
A missing RAW reading remains null. The probe can report an unavailable time
namespace, but future shared-timing GPU collection is blocked until identity is
available. Send the probe output before starting another physical campaign.

No ROOT cause is assigned based only on internal clocks. RAW and performance
counters may share the same hardware/virtual source; matching readings are not
an independent reference. A future external host-time check may still be needed
if the WSL diagnostic shows unexplained disagreements. Nothing in this patch
repairs the host clock or proves old throughput values correct in physical seconds.

## Preserve historical evidence

Legacy plans without a timing-mode field are recognized as `legacy_utc` and keep
the prior five-file source list. Campaign 002 is never retrofitted with invented
monotonic readings. Its existing analysis should be preserved. If it must be
reanalyzed after this patch, use the archived measurement source from commit
`29644f0` and write a new report:

```bash
python -m flexfrag.cli.analyze_profile_campaign \
  ../results/campaigns/rtx4050-cpu-campaign-002 \
  --source-root /path/to/archive/flexfrag/src/flexfrag \
  --output ../results/analysis/rtx4050-cpu-campaign-002-recheck.json
```

Legacy UTC selection remains explicitly approximate; new reports record the
alignment method and clock comparisons. On the supplied real archived campaign,
this path retains all 12 trials, the same 17 warnings and the same throughput
MAPE values: linear 0.752064%, nearest-CPU baseline 0.758676%. Additional analysis
metadata/source hashes change with analyzer version; original files are untouched.

## Verification and remaining scope

Tests cover backward UTC with ordered shared counters, clock-domain mismatch,
missing new metadata, elapsed corruption, exclusion of out-of-window monotonic
queries, capture span, unavailable RAW/time namespace, invalid probe inputs,
changed probe identity and exclusive diagnostic output. Existing collector and
runner tests retain fake GPU subprocesses with updated timing evidence.

Local Python 3.10.14 checks passed: 587 tests, Ruff clean, mypy clean across 136
files. A short clock-only CLI smoke ran in the authoring environment; its time
namespace is unavailable, which is reported rather than invented. No CUDA run,
WSL diagnosis on the user's machine, host-clock correction, commit or push was
performed here. The user's diagnostic is required before choosing further work.

Goodput/statistical efficiency, GPU and memory modeling, controlled resource
sharing, calibrated uncertainty, CPU-sensitive independent workloads, named
baselines, Kubernetes/PyTorch Distributed and heterogeneous multi-node physical
evaluation remain open proposal obligations. This step does not retune the
CPU model after observing holdout errors.

Official Python 3.10 clock semantics and diagnostic fields:
https://docs.python.org/3.10/library/time.html

## RAW reference continuation

After the Windows/WSL host comparison, new collection uses `monotonic_raw_ns_v1`
instead of the performance-counter reference described above. The old format is
still supported for archived analysis. See [raw-clock-timing.md](raw-clock-timing.md)
for the measured evidence, explicit no-fallback guard and the required RAW GPU
pilot. UTC/RAW/performance-counter diagnostic readings remain available.
