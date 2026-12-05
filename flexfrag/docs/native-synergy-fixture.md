# Native Synergy allocation and progress fixture

This advances proposal item 8, upstream baseline semantics, using original
`Cluster`/`Job` components from the locked Synergy source. It does not install a
Synergy scheduling policy in FlexFrag. Full FIFO/Synergy-TUNE scheduler execution,
an adapter, common-runner parity and comparative evaluation remain open.

The upstream commit is `1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c`.
The existing source lock is unchanged. Before and after execution, the runner
checks exact HEAD, checkout cleanliness and the eight reviewed source digests.
Every imported native Python module is additionally reconciled with `git show`
at that commit and its on-disk bytes. No upstream source is patched or copied
into FlexFrag. The original methods perform allocation, peer adjustment,
resource release and progress accounting.

## Fixed synthetic experiment

Protocol: `synergy-allocation-progress-v1`. One rack, one homogeneous server:
2 whole GPUs, 8 CPU cores, 400 native memory units, 200 native storage-speed
units, default network capacity 40. Memory is the upstream simulator's GB-labelled
numeric ledger, not MiB, GPU memory, or a WSL cgroup reservation. Storage and
network are retained for bookkeeping; this fixture does not establish their
physical enforcement or cover their general scheduling behavior.

Every job requests one GPU. Baseline iteration time is 2 s, total work is
20 iterations unless the case says 3, packing and placement penalties are 1,
and declared synthetic speedup is 2. Memory demand is 100 and storage demand
50 unless stated otherwise. Model-name metadata is only for upstream logging.
No workload profile is fitted or imported; the CPU quota campaign's holdouts
remain separate and unused.

The vector order below is `[GPU, CPU, memory, storage, network]`.
Proportional per-GPU allocation is `[1,4,200,100,0]`. A demand allocation for
CPU 2 is `[1,2,100,50,0]`. Oracles are computed independently of native code:
integer progress is `floor(round_time / effective_iteration_time)`, clipped at
total work; attained time increases by the whole supplied round duration.

| Case | Action and independently expected result |
| --- | --- |
| `proportional-fair` | Allocate 5 s with `fair=True`: proportional vector, 2 iterations, attained time 5 s. Declared speedup 2 is ignored for progress in this branch. |
| `demand-speedup` | Allocate 5 s with `fair=False`: demand vector, 5 iterations, attained time 5 s. |
| `tune-direct-fit` | TUNE with fitting demands: same demand vector and 5 iterations. |
| `own-fair-fallback` | Demand CPU 10, memory 100 cannot fit CPU capacity 8. TUNE switches to CPU 4, memory 200, storage 100; resets speedup to 1; executes 2 iterations. |
| `peer-fair-reallocation` | First job CPU 6/memory 100 gets 5 iterations. A second job CPU 4/memory 200 triggers peer tuning. The first is rolled back and reallocated CPU 4/memory 200 with speedup 1: 2 iterations and attained time 5 s, not 10 s. The second gets CPU 4/memory 200, storage 50, speedup 2 and 5 iterations. Both GPUs and all CPU/memory are occupied. |
| `integer-round-floor` | One fair round of 1 s at 2 s/iteration completes 0 iterations, attained time 1 s. |
| `completion-clipping` | Total work 3 iterations, demand-speedup allocation for 5 s: progress clips to 3; attained time remains 5 s. This is native round accounting, not an exact continuous completion time. |
| `two-short-rounds` | Fair 1 s round, release, fair 1 s round: 0 iterations after both rounds, attained time 2 s. Fractional iteration progress does not carry over. Release restores the server's full resource availability. |

The emitted `cases.json` SHA256 is
`e5d42b60ea6ef83aa68914b6654484307b58bb398b8d6111f921b44be57f980d`;
`oracles.json` SHA256 is
`6323e5309d8edecbe54dbb66ac0f4b4a07c5cae5ecf5939be3a5681eaea0db84`.
Unit checks pin both serialized payloads against accidental protocol drift.

There are 8 cases and 11 recorded state snapshots. Each snapshot checks all
job reservations, progress, speedup, attained time, finished status, both native
remaining-duration variants and the server's available resource vector. The
remaining-duration method with `fair=False` always divides by speedup, including
a job last allocated with `fair=True`; it is not substituted for measured JCT.

These cases intentionally expose semantics that a future fixed-work adapter
must map explicitly. They do not prove general resource safety, multi-node
placement, workload ordering, queue fairness, or a continuous-progress mapping.

## Declared compatibility controls

The published simulator targets older Python versions. This fixture uses
Python 3.10 and NumPy 2.2.6, in a subprocess started with `-I -B`:

- `collections.Mapping` is aliased to `collections.abc.Mapping` only inside that
  child process. Original allocation and job methods remain unchanged.
- The deployment-only `numa` import is guarded by a module that raises on any
  operational access. Actual server configuration must have NUMA disabled;
  the result must record zero accesses. NUMA functionality is not implemented
  or tested by this guard.
- A separate bytecode prefix and disabled bytecode writes prevent using the
  checkout's tracked legacy `.pyc` files or creating new ones there.

This is native component execution under those controls, not reproduction of
the entire original software environment. No training framework, GPU, solver,
network download or legacy `requirements.txt` is needed for the probe. NumPy
is an optional dependency and is not added to FlexFrag's core dependencies.

## Run on the user's existing WSL environment

From the repository root, install the optional pinned NumPy dependency if needed:

```bash
~/.local/bin/uv pip install --python "$HOME/venvs/flexfrag-gpu/bin/python" -r setup/synergy-native-requirements.txt
```

Then from `flexfrag/`, with the GPU venv activated:

```bash
python -m flexfrag.cli.probe_synergy_native --lock ../setup/upstream-baselines.lock.json --checkout "$HOME/flexfrag-upstreams-001/synergy" --fixture ../setup/native-synergy/allocation_fixture.py --run-directory ../results/native-synergy-fixture-001
```

Use a new run directory; existing evidence is never overwritten. If the optional
dependency or execution fails, inspect retained `native.stderr`, fix that step
and use a new directory. Do not reapply the patch. The checkout must already
pass the existing pinned source audit.

The runner retains cases/oracles, their SHA256 digests, the exact fixture copy,
cluster config, stdout/stderr, native results, imported module paths/digests,
runtime controls and an execution report. Source verification is repeated even
when execution fails. `success=True` requires matching all oracles, verified
native imports, correct controls and a passing final source audit.

Full scheduler execution, FlexFrag adapter parity and comparison readiness
remain explicitly false; learning goodput remains null. Synthetic speedup 2
is not a measured resource performance model. Next: define the constrained
Synergy adapter's round/progress contract and test its allocation decisions
against this retained native evidence, before adding it to shared comparisons.
The proposal's heterogeneous profiling, learning-goodput validation, physical
execution and broader evaluation requirements remain open.
