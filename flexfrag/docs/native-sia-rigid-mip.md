# Original Sia rigid MIP and placement snapshots

This advances proposal item 8 from batch semantics to actual native scheduling
decisions. It invokes original `SiaPolicy.optimize`, including rigid-job
normalization/damping, the original CVXPY/CBC MIP path, placement conversion and
previous-allocation updates. Upstream commit:
`aaf7a0de7b6cb5eab06ea020467ede5d2fd18e70`.

This is eight small synthetic decision snapshots, not a full trace simulation,
an adaptive-job test, a FlexFrag Sia adapter, or a scheduler performance result.
GPU types are named `slow`/`fast`; they are not measured hardware models.

## Fixed inputs and independent objective oracle

Protocol: `sia-rigid-native-mip-v1`. Each type has one four-GPU node except the
multi-node case, whose slow type has two four-GPU nodes. Jobs are rigid: each
job's requested GPU count is fixed across types. Relative performance inputs
are positive synthetic ratios, not measured goodput or fitted model outputs.

The independent oracle enumerates unallocated/slow/fast for every job, rejects
capacity or checkpoint-lock violations and computes the inspected objective:

- Normalize each job's ratios so its slowest type has value equal to its GPU
  count; use the original rigid reallocation factor for a previous mapping.
- The default exponent is -0.5; power the coefficients, round to two decimals,
  cap at 3000 and minimize their selected sum plus 1.1 per unallocated job.
- A separate positive-exponent case uses p=1, penalty -1.1 and maximizes instead.
- Checkpoint/restore masks other types and requires the previous allocation.
- Compare native objective and allocation against the entire optimal set, rather
  than imposing a made-up CBC tie-breaking rule.

All job names use the source's default 30 s restart penalty. The inspected rigid
factor is `max(age - restarts*30, 0)/(age+30)`, overridden to 1 when attained
service is below 30 s. It dampens alternatives only when a previous type exists.
The constructor's allocation-change lambda is retained; no additional penalty
absent from the inspected source objective is invented by the oracle.

| Case | Fixed feature | Expected optimal objective |
| --- | --- | --- |
| type-preference | One 1-GPU job; slow/fast ratios 1/4 | 0.50 |
| opportunity-cost | Two 4-GPU jobs; ratios 1/4 and 1/2; faster type goes to the first | 0.75 |
| contention-optimum-ties | Add a third 4-GPU job with 1/1 ratios; two globally optimal answers | 1.85 |
| without-previous-mapping | One job with 1/1.2 ratios and seeded age/service 100 s; choose fast | 0.91 |
| previous-mapping-damping | Same data, previous slow mapping; retain slow after damping | 1.00 |
| checkpoint-restore-lock | Previous slow mapping locked while restoring, despite 1/4 ratios | 1.00 |
| two-node-capacity | An 8-GPU job must occupy both slow nodes; a 4-GPU job uses fast | 0.64 |
| positive-fairness-exponent | Opportunity-cost inputs with p=1 and negative no-allocation penalty | 20.00 |

Both history comparison cases use the same seeded age/service metadata; these
are input snapshots, not a reproduced chronological training trace. The oracle
checks every returned job/type/count, each node's GPU occupancy and the native
updated previous-mapping dictionary. Node IDs are local indices within a type,
not physical device IDs. General topology/placement equivalence is not claimed.

Serialized `cases.json` SHA256:
`da32c00de41884ede9ce17214cd1e0c78865d9e54b5345aafb143e329ddd9ff9`.
Inputs, dependency pins and enumerated oracles are saved before native execution.
This is a fixed regression fixture, not an independently measured performance
holdout. Solver timings printed by the source are diagnostics, not latency
benchmark evidence.

## Original solver, declared runtime settings

The fixture calls actual `JobInfo`, `NodeInfo`, `SiaPolicy.populate_valid_configs`
and public `SiaPolicy.optimize`. No rate-model stubs, solver replacement or native
method patches are used. The pinned source calls CBC explicitly; the original
`simulator_config.sia_solver` label alone is not treated as proof of the backend.
CBC availability and package versions are recorded.

Three in-memory simulator settings are explicitly overridden: solver verbosity
false, CBC threads 1, relative optimality gap 0. Original source bytes remain
unchanged. Objective/normalization logic is unchanged. The checkpoint case may
retain a native divide-by-zero warning when zero coefficients are raised to a
negative exponent before source clipping; logs are retained, and constraints
and independent optimum checks must still pass.

Native imports `sia`, `simulator_config`, `utils`, `goodput`, `speedup` are
reconciled against their exact commit bytes. HEAD, cleanliness and all locked
source files are audited before and after even on failure. Interpreter prefix,
package versions, source/fixture/input/oracle/log hashes and stdout/stderr are
retained. The subprocess uses `-I -B` and a separate unused bytecode prefix.

## Dedicated environment and commands

Use a new Python 3.10 environment separate from both existing GPU and batch-probe
environments. The requirement file pins all 15 installed distributions, including
CVXPY 1.4.4 and CyLP 0.91.6 providing CBC. The native execution was tested on
Linux x86_64 using wheels; no GPU or system compiler setup is required for this
fixture. Core FlexFrag requirements do not gain solver/scientific dependencies.

From the repository root:

```bash
~/.local/bin/uv venv --python "$HOME/venvs/flexfrag-gpu/bin/python" "$HOME/venvs/flexfrag-sia-mip-native"
~/.local/bin/uv pip install --python "$HOME/venvs/flexfrag-sia-mip-native/bin/python" -r setup/sia-mip-requirements.txt
```

Keep the core/GPU venv activated for the main CLI; the separate child interpreter
is selected explicitly. From `flexfrag/`:

```bash
python -m flexfrag.cli.probe_sia_rigid_mip --lock ../setup/upstream-baselines.lock.json --checkout "$HOME/flexfrag-upstreams-001/sia" --fixture ../setup/native-sia/rigid_mip_fixture.py --python-binary "$HOME/venvs/flexfrag-sia-mip-native/bin/python" --run-directory ../results/native-sia-rigid-mip-001
```

Use a new run directory. On error inspect retained `native.stderr` and resume
the failed step with a new directory; do not reapply the patch. A successful
report requires all eight native outputs to be globally optimal and feasible
under the enumerated small problem, with final source integrity still passing.

The report distinguishes native policy/MIP execution from whole-trace execution,
adaptive jobs, CPU/memory constraints and a common adapter; the latter flags stay
false. Measured learning goodput stays null. Next: define and validate the bounded
GPU-type decision adaptation using supplied fixed-work inputs, then common-runner
safe transitions/work conservation. The full baseline protocol, learning model
validation and heterogeneous physical evidence remain open thesis requirements.
