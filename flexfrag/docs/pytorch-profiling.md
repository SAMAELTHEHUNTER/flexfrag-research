# Physical training throughput profiling

This is the first physical measurement path for Proposal(10), section 4-2(2),
continuing the CPU predictor at user-confirmed pushed commit `5cb26bc`.
It trains torchvision ResNet18 from random initialization with 10 classes on
CIFAR-10 training images at their native 32 by 32 resolution. This is a small
real training workload for the available RTX 4050, not an ImageNet accuracy
experiment or a completed heterogeneous-cluster evaluation.

## Measurement protocol

Every invocation starts a fresh model, SGD optimizer and seeded data loader.
The architecture is the standard torchvision ResNet18 (no CIFAR stem change).
CPU augmentation is random crop with four-pixel padding, horizontal flip,
tensor conversion and the recorded normalization. Use the same seed, batch,
workers, data, optimizer, precision and step counts across CPU settings.
Training uses FP32 with TF32 and cuDNN benchmarking disabled, and cuDNN
deterministic mode enabled. This does not claim reproducibility across all
hardware, driver versions or host loads.

All data workers use the spawn context and verify they inherit CPU affinity.
The profiler selects the first requested number of available logical CPUs,
restricts affinity before importing PyTorch, and restores the parent's original
affinity on exit. It fixes Torch intra/inter-op threads at one while keeping
the number of data workers fixed across experiments. The CPU topology is
recorded. This is a logical-CPU affinity experiment, not a CFS millicore quota,
an exclusive CPU reservation or an equivalence between SMT and physical cores.
Do not silently convert these settings into quota-controlled simulator profiles.

One step fetches a real batch, transfers it to CUDA, computes cross-entropy,
runs backward and updates parameters. Warmup steps are excluded from timing.
CUDA synchronization drains outstanding GPU work immediately before and after
the measured window; there is no forced synchronization between measured
steps. CPU data loading and transfers are included in elapsed wall time.
Worker startup and dataset download occur before the measured window.
Warmup plus measured steps must fit one epoch of full batches.

The raw report records step/sample throughput, elapsed time, sample count,
training loss, seed, settings, selected CPU topology, Torch/CUDA versions,
GPU name/memory, optional nvidia-smi snapshots, memory availability, source
revision/worktree state and the profiler source hash. GPU peak allocated and
reserved memory cover warmup plus the measured window. The external environment
freeze in `setup/wsl-gpu-requirements-freeze.txt` records installed packages.
Output files are created exclusively; existing runs are never overwritten.

Host memory is not limited by this process. Keep WSL memory settings fixed
across a campaign, inspect available memory and swap, and use representative
memory-sufficient runs. Snapshot values cannot prove that no transient memory
pressure occurred. Exact GPU clocks, thermal state, host load and virtualization
overhead are also experimental factors; the report does not certify isolation.
Keep the laptop plugged in with consistent power/cooling settings and avoid
other GPU workloads during a campaign. A single-GPU WSL run cannot establish
multi-node, GPU-heterogeneity, sharing or migration behavior.

Goodput is explicitly `null`: timing and training loss do not establish
statistical efficiency or useful learning progress. The profiler does not
invent that value or export a misleading `ConfigurationObservation`. This is
a raw throughput collection milestone. Subsequent conversion/validation must
define comparable measurement contexts and the training-progress reference,
retain unknown goodput as unknown, and preserve the existing exact-profile
calibration invariant. Raw throughput can be analyzed independently meanwhile.

## Setup and first GPU smoke run

Use the separate GPU environment already verified on WSL with Python 3.10.14,
Torch 2.9.1+cu128 and torchvision 0.24.1+cu128. The optional direct GPU package
pins are in `setup/pytorch-profiling-requirements.txt`; no core dependency or
Docker pins are changed. Ordinary simulator tests do not need Torch or a GPU.

From the inner `flexfrag` directory:

```bash
source ~/venvs/flexfrag-gpu/bin/activate
python -m flexfrag.cli.profile_training \
  --run-id rtx4050-cifar10-smoke-001 --cpu-count 1 \
  --batch-size 32 --workers 2 --warmup-steps 5 --measured-steps 20 \
  --data-root ~/datasets/cifar10 --download \
  --output ../results/profiles/rtx4050-cifar10-smoke-001.json
```

This downloads CIFAR-10 only if needed and executes real CUDA training. An
unavailable CUDA device fails rather than falling back to CPU. After the smoke
run succeeds, choose CPU levels from the machine's actual available affinity
and topology. Use separate fresh processes and unique run IDs for each repeat.
Increase warmup and measurement duration for a campaign; the smoke run is not
accuracy validation or a final performance result. Declare training CPU points
and held-out intermediate points before collecting/analyzing final results.
Use interleaved/randomized CPU-setting order to assess thermal/order effects.

## Verification and remaining work

The timing and affinity helpers have tests for warmup exclusion, synchronization
boundaries, fixed batch sizes, invalid clocks, failure propagation, topology-ID
selection, worker checks, restoration and output preservation. CLI import/help
does not require Torch. These tests establish measurement plumbing, not physical
accuracy. The first actual GPU run must be verified on the user's RTX 4050;
the development environment used to author this change has no CUDA device.

Authoring checks passed with isolated Python 3.10.14 and the unchanged pinned
core/dev dependencies: 504 tests, including 22 new measurement tests; Ruff
clean and mypy clean across 126 files. The final patch was also checked and
applied to a fresh copy of the 5cb26bc-equivalent source, with all changed
files matching the tested tree. No CUDA training or performance accuracy is
claimed from these checks. No commit or push was performed here.

Next: inspect a real raw report and run a controlled repeat campaign. Then add
provenance-aware throughput transfer validation and an explicit useful-progress
contract before populating goodput predictions. CPU quota and memory control,
GPU/memory modeling, uncertainty calibration, online integration and the full
Kubernetes/PyTorch Distributed prototype remain proposal work. RL stays optional
after the main scheduler and evaluation.

Protocol references:

- https://docs.pytorch.org/docs/2.9/notes/cuda.html (asynchronous execution/timing)
- https://docs.pytorch.org/docs/2.9/data.html (loading, workers and pinning)
- https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html
