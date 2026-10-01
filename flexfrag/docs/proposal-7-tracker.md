# Proposal(7) implementation tracker

Source: `Proposal(7).docx`, edited 2026-09-02, section 4-2. This tracker
records implementation evidence and remaining work; a passing simulator test
is not a measured research result. Update it when a milestone is verified.

| Proposal section | Current evidence | Remaining verification or implementation |
| --- | --- | --- |
| 1. Job and heterogeneous cluster model | `contracts/`, allocation validation, gang placement search and per-device GPU memory check | Communication topology, slowest-worker/collective-communication performance, executable MIG/MPS sharing modes |
| 2. GPU, CPU and memory profiling | `experiments/profiles.py` ingests observations for exact configurations | Short baseline runs per GPU type, incremental GPU model, optimistic CPU/memory profiling, measured sharing/interference, confidence intervals and real workloads |
| 3. Configuration generation and pruning | `policies/pareto.py` removes clearly dominated like configurations in bounded search | Generate meaningful intermediate/saturation candidates from measured profiles; study pruning accuracy and cost on held-out jobs |
| 4. Configuration-aware fragmentation | `metrics/feasibility.py`, `fragmentation.py`, `delta.py` use weighted alternative demands | Estimate demand distributions from a trace or recent arrivals and validate the measure against allocation failures |
| 5. Optimization and online scheduling | Exhaustive feasible decisions and reference policy; `BoundedCandidatePolicy` limits placement probes and objective evaluations, prunes like configurations and returns its valid incumbent after a best-effort time cutoff | Small-instance binary MILP with explicit capacities, share/gang and migration constraints; topology scoring; local search beyond one running-job change; hard decision-time guarantee or interruptible scoring; objective gap and runtime studies |
| 6. Fairness, migration and reproducibility | Reference pending-wait threshold, transition delay, boundary history, pending-time and scheduler-runtime metrics | Fairness debt in objective; bounded policy starvation prevention; uncertainty threshold and minimum residence; safe iteration/checkpoint/container/collective costs; effective-batch invariants during rescaling |
| 7. Kubernetes prototype | No Kubernetes scheduler/controller or PyTorch Distributed executor in this package | Cluster monitor, profile store, candidate generator, gang placement, safe rescaling controller, prediction and decision logging |
| 8. Evaluation and baselines | Fixed-horizon synthetic YAML scenarios; exhaustive/FIFO/NoOp comparisons | Physical heterogeneous multi-node measurements; trace-driven validation; Kubernetes, Best-Fit, FGD, Synergy-TUNE, Sia and sequential baselines; repeat runs and uncertainty reporting |
| 9. Coefficients, sensitivity and ablation | Explicit normalized goodput, fragmentation and transition parameters | Separate tuning/evaluation workloads, interference term, sensitivity sweeps, component ablations and report-ready analysis |

The proposal excludes dynamic tensor/pipeline parallelism, inference
scheduling and data-cache management from its core scope. The tiny scenarios
use supplied rates, so no performance-improvement claim follows from them.
