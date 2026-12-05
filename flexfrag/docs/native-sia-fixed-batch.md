# Native Sia fixed-batch and goodput boundary

This advances proposal item 8, the Sia baseline mapping, by executing original
`GoodputFunction` and `UncachedSpeedupFunction` components at locked commit
`aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70`. It does not execute Sia's MIP,
placement policy, job/epoch progress or full simulator, and adds no compare policy.

## Finding that controls the adaptation

The original optimizer with `tune_bsz=False` fixes its requested batch-search
range, but integer local batches and accumulation can make the actual effective
global batch larger. Requested 320, replicas 3 and atomic limit 16 produce
atomic batch 16 and six extra accumulation steps: `3*16*(6+1) = 336`.
Without accumulation, requested 320 and replicas 3 produce `3*107 = 321`.

Those candidates cannot enter the current common fixed-work workload as batch
320. The probe constructs actual FlexFrag batch-preserving contracts to check
acceptance; it never silently changes total processed samples or job work.
Exact batch matching is only one eligibility condition, not proof of complete
scheduler adaptation or scientific equivalence of training.

## Fixed synthetic oracles

Protocol `sia-fixed-batch-components-v1` has 12 batch cases plus one statistical
contrast. Inputs are frozen before execution. Cases below use a single node.

| Requested batch | Replicas | Atomic limit | Accumulation allowed | Native atomic | Extra accumulations | Effective batch |
| --- | --- | --- | --- | --- | --- | --- |
| 32 | 1 | 32 | no | 32 | 0 | 32 |
| 32 | 2 | 32 | no | 16 | 0 | 32 |
| 32 | 3 | 32 | no | 11 | 0 | 33 |
| 320 | 1 | 16 | yes | 16 | 19 | 320 |
| 320 | 2 | 16 | yes | 16 | 9 | 320 |
| 320 | 3 | 16 | yes | 16 | 6 | 336 |
| 320 | 4 | 16 | yes | 16 | 4 | 320 |
| 320 | 5 | 16 | yes | 16 | 3 | 320 |
| 320 | 7 | 16 | yes | 16 | 2 | 336 |
| 320 | 8 | 16 | yes | 14 | 2 | 336 |
| 320 | 3 | 320 | no | 107 | 0 | 321 |
| 320 | 8 | 320 | no | 40 | 0 | 320 |

The thirteenth case repeats the three-replica/atomic-16 case with different
synthetic gradient statistics. Seven of thirteen cases preserve their requested
batch exactly. The other six are rejected by the common batch contract.

Serialized `cases.json` SHA256:
`5fe6e49e7e34befa49b9987b8a700c405f8e10dac3174efc11d891b80c401e7a`.

Performance parameters are explicitly synthetic: compute time 1, replicated
network time 1, no batch-size slopes, overlap exponent 1. The source's single-
replica network epsilon is retained. Thus step time is extra accumulations + 2
for replicated cases. The normalizer uses each case's native one-GPU optimized
baseline, not a measured RTX 4050 baseline.

With synthetic squared-gradient/variance `(1,0)`, efficiency is requested/effective
batch. For the 336 case, throughput is 42 synthetic samples per time unit and
model goodput is 40. Changing statistics to `(0,1)` leaves throughput 42 but
changes model goodput to 42. This demonstrates that throughput alone does not
identify learning goodput. Neither set of statistics is measured training data.
The report keeps these model values explicitly synthetic and measured learning
goodput null. No performance-model fitting is performed.

Oracles independently check atomic batch, accumulation, effective batch,
throughput, efficiency, model goodput, uncached goodput and normalized speedup.
The original speedup class and its model are executed; they are not replaced
with rate-table stubs.

## Separate native environment

The original code uses `np.int`, available in the pinned NumPy 1.23.5. A dedicated
Python 3.10 environment uses NumPy 1.23.5, SciPy 1.10.1, autograd 1.6.2 and future
1.0.0. Do not install these pins in the existing GPU environment. No NumPy alias
patch, replacement module, solver, CVXPY or GPU library is used in this fixture.

From the repository root:

```bash
~/.local/bin/uv venv --python "$HOME/venvs/flexfrag-gpu/bin/python" "$HOME/venvs/flexfrag-sia-native"
~/.local/bin/uv pip install --python "$HOME/venvs/flexfrag-sia-native/bin/python" -r setup/sia-fixed-batch-requirements.txt
```

Then from `flexfrag/`, with the existing GPU/core environment still activated:

```bash
python -m flexfrag.cli.probe_sia_fixed_batch --lock ../setup/upstream-baselines.lock.json --checkout "$HOME/flexfrag-upstreams-001/sia" --fixture ../setup/native-sia/fixed_batch_fixture.py --python-binary "$HOME/venvs/flexfrag-sia-native/bin/python" --run-directory ../results/native-sia-fixed-batch-001
```

The core runner launches that separate interpreter with `-I -B`, preserves its
venv entry-point path, checks actual prefix and dependency versions, and avoids
reading or writing upstream legacy bytecode. It audits HEAD/cleanliness and the
locked files before/after execution, reconciles both imported source modules
with exact commit bytes, and retains input/fixture/source/log hashes. Existing
run directories are never overwritten. On failure inspect `native.stderr` and
resume the failed step with a new run directory; do not reapply the patch.

## Next implementation decision

A fixed-work Sia adaptation must explicitly restrict candidates to actual
preserved batches and use supplied configuration rates. It must document the
change from native statistical-goodput/epoch semantics. Measured learning
comparison would instead require validated gradient/statistical-efficiency data.
Neither path may substitute throughput or the synthetic parameters here for
measured learning goodput. Native optimization/placement decisions and then a
constrained common-runner mapping remain the next gates, alongside the shared
baseline protocol and broader physical validation. This probe establishes
component semantics only, not a completed Sia baseline or a research result.
