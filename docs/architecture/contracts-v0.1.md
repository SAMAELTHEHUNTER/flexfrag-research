# FlexFrag Normalized Contracts v0.1

## Purpose

FlexFrag uses normalized contracts between workload adapters, scheduling
policies, and the simulation engine. Upstream Sia, Synergy, and FGD structures
must be converted through adapters rather than imported directly into the core.

## Design principles

1. Use explicit canonical units.
2. Preserve GPU heterogeneity and individual device identities.
3. Represent CPU, memory, and fractional GPU demands.
4. Separate resource demand from predicted performance.
5. Allow multiple valid configurations for each job.
6. Record uncertainty, interference, fairness, and migration information.
7. Keep contracts independent of any specific scheduling policy.

## Canonical units

| Quantity | Unit | Representation |
|---|---|---|
| Time | seconds | non-negative float |
| CPU | millicores | non-negative integer |
| Memory | MiB | non-negative integer |
| GPU capacity | milliGPU | integer from 1 to 1000 per device |
| GPU memory | MiB | non-negative integer |
| Throughput | steps per second | non-negative float |
| Goodput | useful samples per second | non-negative float |
| Energy | joules | non-negative float |

Using integer millicores, MiB, and milliGPU avoids floating-point ambiguity for
resource feasibility checks.

## Cluster contracts

### GPUDeviceSpec

Describes one independently allocatable GPU device:

- `device_id`: unique within its node
- `gpu_type`: normalized hardware model identifier
- `memory_mib`: physical GPU memory
- `capacity_milli`: allocatable capacity, normally 1000
- `attributes`: optional adapter-specific metadata

### NodeSpec

Describes one cluster node:

- `node_id`: globally unique node identifier
- `rack_id`: optional failure-domain or topology identifier
- `cpu_millicores`: total allocatable CPU
- `memory_mib`: total allocatable host memory
- `gpus`: list of GPU devices
- `attributes`: optional adapter-specific metadata

### ClusterSpec

Describes the complete simulated cluster:

- `cluster_id`
- `nodes`
- `attributes`

Node identifiers must be unique. GPU device identifiers must be unique within
each node.

## Workload contracts

### JobConfiguration

Represents one valid execution configuration:

- GPU type
- replica count
- milliGPU per replica
- CPU millicores per replica
- host memory MiB per replica
- global and local batch sizes
- gradient-accumulation steps
- predicted throughput
- predicted goodput
- prediction uncertainty

A job may contain several configurations across GPU types and replica counts.

### JobSpec

Represents one submitted workload:

- unique job identifier
- submission time
- total training steps or equivalent work
- minimum and maximum replicas
- priority and fairness weight
- application and interference classes
- valid configurations
- optional deadline
- adapter metadata

## Allocation contracts

An allocation records:

- scheduling timestamp
- selected job configuration
- assigned node and GPU device for every replica
- reserved CPU, memory, and milliGPU
- expected throughput and goodput
- migration or restart cost
- allocation generation number

Allocations must not exceed node or device capacity.

## Scheduler input

This input is implemented by `SchedulingRound`. Each included job must have
exactly one `JobRuntimeState`, which records its lifecycle status, completed
work, attained service, observed throughput and goodput, interference,
restarts, migrations, and last transition time.

A scheduling round also enforces:

- Jobs cannot appear before their submission time.
- Completed work cannot exceed the job's total work.
- Transition timestamps cannot be in the future.
- Running jobs must match the jobs with active allocations.
- Active allocations must pass cross-contract feasibility validation.

Each scheduling round receives:

- current time
- cluster state
- pending jobs
- running jobs
- current allocations
- observed progress and performance
- prediction uncertainty
- scheduling history

## Scheduler output

This output is implemented by `SchedulingDecision`. A decision represents the
desired allocation and action set for one scheduling round.

A scheduling decision enforces:

- Allocation identifiers are unique.
- A job cannot receive multiple allocations in one decision.
- Preemption and pending-job identifiers cannot contain duplicates.
- Allocated, preempted, and deliberately pending job sets are disjoint.
- Objective-component names cannot be blank.
- Objective-component values must be finite.

A scheduling decision contains:

- allocations to start or retain
- allocations to resize or migrate
- jobs to preempt
- jobs deliberately left pending
- objective components and decision diagnostics

## Source mapping

| FlexFrag concept | Sia | Synergy | FGD |
|---|---|---|---|
| GPU type/configuration | Heterogeneous speedup profiles | GPU demand | GPU model/device |
| Throughput/goodput | Application and goodput models | Iteration time | Not modeled |
| CPU and memory | Limited treatment | Primary tuning dimensions | Placement constraints |
| Fractional GPU | Not primary | Not primary | milliGPU |
| Fragmentation | Not primary | Not primary | Fragmentation metrics |
| Interference | Extension point | Resource sensitivity | Extension point |

## Validation invariants

- Identifiers cannot be empty.
- Capacities and demands cannot be negative.
- A GPU request cannot exceed device capacity.
- Replica counts must be positive.
- Job configuration identifiers must be unique within a job.
- Cluster node identifiers must be unique.
- GPU device identifiers must be unique within a node.
- Predicted throughput, goodput, and uncertainty cannot be negative.
- Minimum replicas cannot exceed maximum replicas.
- Every allocation must reference an existing job configuration and device.

## Cross-contract feasibility validation

Pydantic validates the internal structure of each individual contract.
Cross-contract checks are implemented separately because they require cluster,
workload, and allocation information at the same time.

`validate_allocation` checks one allocation against its associated job and
cluster:

- The allocation references the expected job.
- The selected configuration exists in the job.
- The number of placements equals the configuration replica count.
- Each placement reserves the CPU, memory, and milliGPU required by the
  selected configuration.
- Every referenced node and GPU device exists.
- The physical GPU type matches the selected job configuration.
- The allocation does not exceed node or device capacity.

`validate_active_allocations` checks the complete active allocation set:

- Allocation identifiers are unique.
- A job has at most one active allocation.
- Every allocated job exists.
- Combined CPU and memory reservations do not exceed node capacity.
- Combined fractional or full GPU reservations do not exceed device capacity.

These validators do not modify simulator state. The simulation engine must run
them before accepting a scheduling decision.

## Versioning

Serialized contracts include `schema_version`. Breaking changes require a new
schema version and explicit adapter migration.
