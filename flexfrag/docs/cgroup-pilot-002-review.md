# Verified limited-training pilot 002

Proposal(10), section 4-2(2): CPU and host-memory profiling prerequisites.
This review records the uploaded `FlexFrag_cgroup_pilot_002.zip`, not a fitted
performance model or a completed evaluation campaign.

## Provenance and verification

- Recorded clean revision: `e25e7b00f6d1aebfa1d6bc29a704ef487441670f`.
- Manifest SHA256 values for all four archived attempt files matched their bytes.
- Profile SHA256 matched `execution.json`:
  `1741ed5755e8fe0fdb859068f924259760cb91b45b3eadd8b15d9b9e9be11d4e`.
- All five recorded measurement source hashes matched the reviewed implementation.
- The core RAW timing validator accepted the recorded boundaries and elapsed time.
- Profile revision matched invocation revision; recorded Git status was clean.
- The complete cgroup summary was independently reproduced from before/after
  snapshots with the reviewed helper, including identity and counter checks.
- Sample counts and throughput arithmetic were independently reproduced.
- Service and launcher both completed successfully; the report exists.

These checks establish internal consistency and source provenance. They are
not external clock calibration, independent replication, thermal-stationarity
certification or proof against all resource-accounting limitations.

## Observations

| Quantity | Recorded value |
| --- | --- |
| Workload | ResNet18/CIFAR10, FP32, RTX4050 Laptop GPU |
| Logical affinity | 0,2,4,6 |
| Aggregate CPU bandwidth | 100000 us per 100000 us period |
| Charged host-memory ceiling | 4294967296 bytes (4 GiB) |
| Swap ceiling / observed swap | 0 / 0 bytes |
| Warmup / measured steps | 500 / 1000 |
| Batch / workers / seed | 32 / 2 / 0 |
| RAW measured elapsed | 23.145095215000765 s |
| Measured throughput | 43.205698257481416 steps/s |
| Samples processed | 32000 |
| Charged memory peak | 4039090176 bytes (3.761695862 GiB) |
| Headroom against configured ceiling | 244.0234375 MiB |
| CPU periods / throttled periods, full snapshot interval | 487 / 376 |
| CPU usage, full snapshot interval | 46679583 us |
| Memory events max / oom / oom_kill deltas | 0 / 0 / 0 |
| Goodput | unavailable; null |

The observed memory peak was 94.0424% of the configured ceiling. This one short
pilot did not hit the ceiling or OOM; it does not prove that a longer run will
fit or that 4 GiB is an appropriate training budget for every configuration.
The direct cgroup memory peak again differs from the systemd exit-summary
memory peak; the values above use the retained cgroup file reading.

CPU deltas bracket imports, setup, warmup and training, not just the 23.145 s
measurement window. Dividing the full-interval CPU time by that training-only
elapsed time would be invalid. Throttled periods confirm bandwidth control
was active; quota remains a ceiling rather than exclusive CPU ownership.

The earlier affinity-only campaign used different windows and resource
semantics. This pilot is not a controlled comparison with that campaign; no
performance gain, degradation attributable solely to quota, model advantage,
useful-learning goodput or scheduler improvement is established here.

## Required diagnostic completion before a resource campaign

Both `nvidia_smi_before` and `nvidia_smi_after` were null. The old command helper
suppressed missing-executable, timeout and nonzero-exit details, so this archive
cannot distinguish those causes. CUDA training itself succeeded. There is no
continuous GPU telemetry in this single-pilot launcher.

The next instrumentation change records command path, exit code, output,
stderr and exceptions. If PATH does not find nvidia-smi, it tries NVIDIA's
documented WSL location `/usr/lib/wsl/lib/nvidia-smi`; this is a targeted
compatibility path, not a proven diagnosis of the historical nulls.

The next cgroup snapshots also retain keyed `memory.stat` and raw
`memory.pressure` text, or explicit null if absent. Memory-stat fields include
both byte quantities and counters; categories overlap (for example shmem is
part of file). Do not sum every field or label every value as bytes. A single
snapshot's category breakdown is not the breakdown at the historical peak.

One pilot 003 with unchanged resource, affinity, worker and window settings
will check these diagnostics. The old records remain intact. After reviewing
it, predeclare CPU-quota/memory budgets, common measurement protocol, repeats
and independently held-out configurations before collecting a new campaign.
Do not retrospectively convert affinity records into quota observations or
reuse inspected holdouts to tune a model.

Primary interface references:
- https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html
- https://docs.nvidia.com/cuda/wsl-user-guide/
