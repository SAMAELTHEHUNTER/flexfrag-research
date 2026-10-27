# RAW reference timing after the Windows/WSL comparison

Base: the user's confirmed clean/pushed `a7d680b`. This is a measurement correction
for Proposal(10), section 4-2(2), before additional physical CPU/GPU profiling.
It does not change the scheduler, CPU interpolation rule, training workload,
optimizer, CPU masks, batch, worker count, number of steps or core dependencies.

## Evidence for this scoped change

The uploaded `wsl-host-clock-001.json` contains 31 readings and 30 adjacent
intervals, recorded on the RTX 4050 WSL host between 11:35:42 and 11:36:12 Tehran
time on 27 October 2026. It records a constant Windows Stopwatch frequency of
10,000,000 ticks/s. The host-probe source hash matches the supplied script;
recomputation of every interval and aggregate matches its saved results.

The Windows counter elapsed is 30.0097568 s. Its possible guest monotonic elapsed
range, accounting for request/response latency, is 30.066205082–30.067197095 s;
its RAW range is 30.009222608–30.010201563 s. Windows elapsed lies outside the
monotonic bracket for 28/30 adjacent intervals and inside the RAW bracket for all
30. The largest recorded round trip is 0.001632413 s. Thus RAW is the better
supported reference in this particular clock-only comparison. The result neither
proves physical time accuracy nor establishes behavior under GPU load. Windows
and WSL can share underlying hardware clock sources. No root cause in NTP, WSL,
driver or hardware is assigned, and no host/system time setting is modified.

Evidence file SHA256:
`c9882d2dd783d557c8aa81dc1cff8b8654e0d20289ee1dedd1b335611a5ec10a`.
Host-probe script SHA256:
`aaebb78c1410dd9c896410736d88a1b23e7e79359b82f5e7d2a0e2e86b9b5c45`.
The raw diagnostic archives remain outside tracked source and must be retained.

## New collection protocol

New campaign plans declare `monotonic_raw_ns_v1`. Training and telemetry both use
Linux `clock_gettime(CLOCK_MONOTONIC_RAW)` for the elapsed/containment reference.
Each capture retains the RAW start and completed RAW read, performance-counter
start/completion reads and UTC. RAW and performance-counter reads are sequential;
these captures do not claim simultaneity. UTC is for labels/diagnostics.

Training throughput and the minimum-duration guard use the RAW interval between
the two synchronized measurement boundary starts. The existing measurement helper
receives RAW nanoseconds converted to seconds. The analyzer verifies this elapsed
arithmetic, the plan/report timing-mode match, clock implementation, boot and
time-namespace identity. Query containment and chronology use RAW boundaries,
including the conservative completed-capture bounds. A missing/failed/backward
RAW reading stops collection/validation; there is no fallback to perf_counter.
The existing source/revision/package guards and exclusive attempts remain.

`sample_gpu` now also uses this RAW reference; both sides share the same mode.
RAW-versus-performance-counter and UTC discrepancies remain recorded diagnostics.
They do not cause rates to be rewritten. Polling/cooldown sleep calls remain OS
sleep requests; they are not treated as an external duration reference, and fixed
cooldown does not imply equal temperatures. Statistical efficiency/goodput stays
unmeasured, and affinity remains different from an enforced CPU quota/reservation.

## Compatibility and verification sequence

The analyzer still supports original `legacy_utc` plans (five measured source
files) and `perf_counter_ns_v1` plans (six measured source files). New RAW plans
also retain six source hashes, with changed source bytes. Historical readings
need not invent the newly added completed-RAW field. Archived analysis selects
its reference from its original plan/report mode. Reanalysis after collector
changes requires its matching archived `--source-root` and a new output path.

Do not rerun an old plan, scale old rates using the 0.19% probe difference, or
pool earlier pilot/campaign results with new RAW data. That difference belongs
to one probe; no per-run correction factor for the old campaign was measured.
The supplied campaign 002 regression retains all original rates, predictions,
error metrics and 17 warnings. It is not upgraded to a RAW-measured campaign.

Apply the patch and run the existing code checks first. A clock-only preflight
can then verify Linux RAW support and identity before any GPU work:

```python
from flexfrag.experiments.clock_measurement import (
    RAW_TIMING_MODE, capture_clock, clock_context, reference_bounds, validate_context,
)
context = clock_context(RAW_TIMING_MODE)
validate_context(context)
print(context)
print(reference_bounds(capture_clock(RAW_TIMING_MODE), RAW_TIMING_MODE))
```

Actual RAW GPU timing is still pending on the user's machine. After source tests
and committing, perform a newly identified RAW pilot with telemetry before a fresh
full paired campaign. Preserve every failed or successful attempt and inspect
clock comparisons and thermal/order effects. The old `probe_clocks` CLI remains
a diagnostic comparing perf_counter, UTC and RAW; it is not the training reference.

## Local checks and remaining proposal work

Python 3.10.14: 595 tests, Ruff clean and mypy clean across 136 files. New cases
verify RAW elapsed despite an adjusted-counter drift, RAW-only query containment,
explicit failure on missing RAW, capture boundaries, new-plan timing-mode guards
and unchanged throughput scores. Existing tests retain legacy UTC and performance-
counter compatibility. Local RAW primitives and fake GPU plumbing are tested;
no actual CUDA training or Windows/WSL runtime verification occurred here.

This improves validity of the physical profiling input. Independent workloads,
CPU-sensitive cases, GPU/memory models, useful-learning-progress measurements,
calibrated uncertainty, named baselines, Kubernetes/PyTorch Distributed and
heterogeneous multi-node physical evaluation remain required. No scheduler or
CPU-model improvement follows from selecting the more consistent timer.

Clock semantics: https://docs.python.org/3.10/library/time.html
Windows Stopwatch: https://learn.microsoft.com/en-us/dotnet/api/system.diagnostics.stopwatch
