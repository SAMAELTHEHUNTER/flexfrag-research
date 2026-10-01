# Proposal(7) implementation tracker

Source: `Proposal(7).docx`, edited 2026-09-02, section 4-2. This tracker
records implementation evidence and remaining work; a passing simulator test
is not a measured research result. Update it when a milestone is verified.

| Proposal section | Current evidence | Remaining verification or implementation |
| --- | --- | --- |
| 1. Job and heterogeneous cluster model | `contracts/`, allocation validation, gang placement search and per-device GPU memory check | Communication topology, slowest-worker/collective-communication performance, executable MIG/MPS sharing modes |
| 2. GPU, CPU and memory profiling | `experiments/profiles.py` ingests observations for exact configurations and records the observed goodput range when at least two samples exist | Short baseline runs per GPU type, incremental GPU model, optimistic CPU/memory profiling, measured sharing/interference, statistical confidence intervals and real workloads |
| 3. Configuration generation and pruning | `policies/pareto.py` removes clearly dominated like configurations in bounded search | Generate meaningful intermediate/saturation candidates from measured profiles; study pruning accuracy and cost on held-out jobs |
| 4. Configuration-aware fragmentation | `metrics/feasibility.py`, `fragmentation.py`, `delta.py` use weighted alternative demands | Estimate demand distributions from a trace or recent arrivals and validate the measure against allocation failures |
| 5. Optimization and online scheduling | `policies/milp.py` gives an enumerative binary MILP for the current objective with one option per job, capacity/share and migration constraints; `BoundedCandidatePolicy` limits probes and evaluations, prunes like configurations and returns its valid incumbent after a best-effort time cutoff; the objective can reward serving a job's current pending wait | Independent compact MILP formulation, calibrated fairness debt and measured interference terms; topology scoring; local search beyond one running-job change; hard decision-time guarantee or interruptible scoring; objective gap and runtime studies |
| 6. Fairness, migration and reproducibility | Reference pending-wait threshold; optional normalized reward for serving accumulated current pending wait; bounded policy can preempt one running job for an overdue job and enforce minimum residence before reconfiguration; an optional observed-range guard requires nonoverlapping goodput ranges for solo configuration upgrades; transition delay, boundary history, pending-time and scheduler-runtime metrics | Validate fairness weight against held-out workloads and demonstrate starvation bounds beyond one preemption/search budget; statistically calibrated uncertainty and joint-decision confidence guard; safe iteration/checkpoint/container/collective costs; effective-batch invariants during rescaling |
| 7. Kubernetes prototype | No Kubernetes scheduler/controller or PyTorch Distributed executor in this package | Cluster monitor, profile store, candidate generator, gang placement, safe rescaling controller, prediction and decision logging |
| 8. Evaluation and baselines | Fixed-horizon synthetic YAML scenarios; exhaustive/FIFO/NoOp comparisons and a defined small-instance Best-Fit packing heuristic | Physical heterogeneous multi-node measurements; trace-driven validation; Kubernetes scheduler, FGD, Synergy-TUNE, Sia and sequential baselines; verify that the packing heuristic matches the intended published Best-Fit baseline; repeat runs and uncertainty reporting |
| 9. Coefficients, sensitivity and ablation | Explicit normalized goodput, fragmentation, transition and pending-wait parameters; `experiments/sensitivity.py` reruns one fixed scenario at specified values of a single weight, including zero-component ablations | Separate tuning/evaluation workloads, measured interference term, multiple traces, statistical uncertainty and report-ready analysis |

The proposal excludes dynamic tensor/pipeline parallelism, inference
scheduling and data-cache management from its core scope. The tiny scenarios
use supplied rates, so no performance-improvement claim follows from them.
