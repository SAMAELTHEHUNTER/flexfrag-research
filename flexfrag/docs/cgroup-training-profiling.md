# CPU bandwidth and charged host-memory profiling

This step advances Proposal(10), section 4-2(2): controlled CPU/memory
measurements before a resource-configuration performance model. It does not
complete optimistic profiling, goodput estimation, scheduler integration or
multi-node evaluation.

## Preconditions observed on the WSL host

The user supplied these terminal results on 2026-10-27 (Asia/Tehran):

- cgroup v2 with cpu and memory controllers; active systemd user manager and
  `Delegate=yes`. The interactive shell was in `/non-systemd`.
- A transient user service read back `cpu.max=100000 100000`,
  `memory.max=536870912`, `memory.swap.max=0`; its Python child inherited the
  service cgroup. Listed ancestors had no tighter CPU or memory ceilings.
- Four concurrent CPU workers consumed 6.191467 CPU seconds over
  6.168184068 RAW seconds (1.003775 CPU equivalents). All 62 bandwidth periods
  recorded throttling. All workers exited successfully in the same cgroup.
- A separate 64 MiB service reached `memory.peak=67108864`; its child requesting
  128 MiB was killed with SIGKILL. Deltas: `max=53`, `oom=1`, `oom_kill=1`.
  The diagnostic parent survived and exited successfully.

These are user-provided enforcement preflights, not training performance
results. The systemd exit-summary memory peak differed from the direct cgroup
readings; use the retained `memory.peak` file value for this instrument.
The 64 MiB OOM limit is **not** the proposed training budget.

## Execution and records

`python -m flexfrag.cli.profile_limited_training` starts one temporary systemd
user service with the invoking virtual environment's interpreter. It sets the
CPU bandwidth period to 100 ms, the requested quota and memory cap, disables
swap, and stops the service on OOM. It uses literal argument arrays with
systemd argument expansion disabled. No root access, hierarchy writes or
permanent service configuration are needed.

The launcher requires a clean Git tree and a new attempt directory. It records
an invocation (unit, command, revision, five measurement source hashes), a
combined log, and execution status. Success also records the profile SHA256.
It checks source files and Git state again after training. Failure is retained;
there is no automatic retry, overwrite, CPU fallback or quota fallback. An
interrupted launcher attempts to stop its uniquely named service; the service
also has its own runtime limit. Launcher logs are not a continuous GPU thermal
telemetry stream.

Before importing Torch, the training process verifies its actual local
`cpu.max`, `memory.max` and zero swap ceiling and reads ancestor limits. A
smaller ancestor CPU/memory bound, smaller `memory.high`, or nonzero CPU burst
allowance is rejected. CPU affinity remains a separate setting. Each spawned
DataLoader worker checks both inherited affinity and cgroup membership.

`environment.resource_control` records snapshots before Torch import and after
training, including local/ancestor limits, effective cpusets, cgroup inode,
`cpu.stat`, `memory.events`, current/peak charged memory and swap use. Identity
and limit changes, counter resets, or observed OOM reject a successful profile.
The snapshots bracket imports, setup, warmup and training; their counter deltas
are **not** measurement-window-only CPU or memory statistics. Sampling stays
outside the CUDA-synchronized RAW throughput window. Workers may still be alive
at the final snapshot, so the snapshot is not a post-exit accounting record.
A service killed before that snapshot may retain only its invocation, error log
and failed execution status, with no final cgroup counters or successful profile.

The successful JSON keeps the existing throughput fields and null goodput.
Its CPU-control description identifies the bandwidth ceiling plus affinity;
`host_memory_limit_enforced_by_profiler=true` means cgroup control was requested
and verified. Ordinary affinity-only invocations retain that field as false
and have `resource_control=null`; they do not acquire quota semantics.

## One pilot after committing the implementation

From the activated GPU environment, in `~/flexfrag-research/flexfrag`:

```bash
python -m flexfrag.cli.profile_limited_training \
  --cpu-quota-us 100000 \
  --memory-max-mib 4096 \
  --timeout-s 600 \
  --run-directory ../results/pilots/rtx4050-cgroup-pilot-001 \
  -- \
  --run-id rtx4050-cgroup-pilot-001 \
  --cpus 0,2,4,6 \
  --batch-size 32 \
  --workers 2 \
  --warmup-steps 500 \
  --measured-steps 1000 \
  --minimum-elapsed-s 15 \
  --seed 0 \
  --data-root "$HOME/datasets/cifar10"
```

This is one instrumentation pilot, not a new fitted/holdout campaign. Do not
compare its short-window rate as evidence of improvement over the RAW campaign.
Inspect the record, memory pressure and throttling before fixing a new protocol.
The existing affinity-only campaign analyzer is not a quota/memory campaign
analyzer; do not feed these records into it or the simulator's goodput model.

## Pilot verification checkpoint

The integrated pilot at clean revision `e25e7b0` completed on the user GPU.
Its uploaded evidence, RAW arithmetic, source hashes and cgroup counter summary
were independently checked. See `cgroup-pilot-002-review.md`. CPU throttling
was observed without OOM; charged memory peaked at 3.7617 GiB under a 4 GiB cap.
The pilot lacked a memory category breakdown and both SMI snapshots were null.
The next instrumentation adds keyed memory statistics/PSI and explicit SMI
error records with a documented WSL executable fallback. Pilot 003 must verify
these additions before a quota/memory campaign is specified. This is not a
completed performance model or a scheduler result.

## Interpretation and remaining work

CPU quota is an aggregate bandwidth **ceiling**, not an exclusive reservation
or a guaranteed entitlement under host contention. Ancestor ceilings may be
shared with other services. Guest-reported logical CPUs retain the earlier
WSL topology limitations. Charged host memory includes more than Python RSS
and excludes GPU VRAM; pre-existing shared page-cache charging, reclaim and
host pressure can affect results. No cache-management claim follows.

Next: verify this single CUDA pilot, then predeclare resource budgets, worker
controls, repeats, warmup/window lengths and independent holdout configurations
for a CPU-quota/memory experiment. Keep the previous affinity campaign as a
separate experimental domain. No model accuracy or scheduler improvement is
established by the resource-control implementation or its unit tests.

Primary interface references:
- https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html
- https://www.freedesktop.org/software/systemd/man/255/systemd-run.html
- https://www.freedesktop.org/software/systemd/man/255/systemd.resource-control.html
