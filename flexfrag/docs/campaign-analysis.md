# Offline throughput validation of an affinity campaign

This step follows the paired measurement campaign committed at `29644f0` and
advances Proposal(10), section 4-2(2): estimate performance at CPU allocations
not measured during fitting. It does not change collection settings or schedule
jobs. Analysis needs core/dev dependencies; it does not import Torch or query a
GPU. Collection and analysis source identities are recorded separately.

From the package directory:

```bash
python -m flexfrag.cli.analyze_profile_campaign \
  ../results/campaigns/rtx4050-cpu-campaign-002 \
  --output ../results/analysis/rtx4050-cpu-campaign-002.json
```

The output must be a new file outside the campaign directory. Preserve the raw
campaign unchanged. To analyze older data after collector source changes, pass
`--source-root /path/to/archived/flexfrag/src/flexfrag` for its five measured source
files. The analysis verifies those hashes against the archived plan; it does not
require the analyst's current HEAD/packages to equal the collection environment.

## Integrity and comparability

Before computing errors, the analyzer checks the plan digest, complete ordered
execution manifest, profile digests and roles, expected profile/log/telemetry file
sets, measurement-source hashes, each report against its plan, fixed runtime and
training controls, finite loss, unavailable goodput, and GPU telemetry identity.
Failed telemetry queries are rejected. It records new hashes of all inputs;
telemetry and log hashes were not attested by the original collection manifest.
These checks establish consistency of the supplied evidence, not cryptographic
proof of the hardware or external load. Identical dataset paths/sizes do not prove
identical dataset bytes. Affinity is never relabeled as a millicore quota, and
host-memory sufficiency/reservation remains unestablished.

## Fitting and scoring

The arithmetic mean of all training repeats at affinity counts 1 and 4 supplies
the two anchors. Linear interpolation predicts counts 2 and 3 with weights 1/3
and 2/3. Every holdout repeat is scored; none contributes to anchors. A baseline
uses the nearest endpoint mean. Reported MAE and MAPE weight the six holdout runs
equally. Means, sample SD, range and CV describe repeats; they are not confidence
intervals. Seeds are paired blocks, not independent physical environments.

This is the throughput component of the existing CPU interpolation rule in a
separately named affinity diagnostic. The existing `CpuProfileModel` uses declared
resource configurations and requires goodput observations; real reports here have
unknown goodput and no enforced CPU/memory quota. Thus the analyzer does not
fabricate `ConfigurationObservation` records, insert zeros for goodput, or modify
the scheduler/model contracts. Its predictions are scoped to this GPU, workload,
batch, workers, training window and logical CPU masks.

## Time and telemetry limitations

Throughput remains measured steps divided by the recorded synchronized monotonic
elapsed time. UTC timestamps are used only for approximate telemetry selection.
A query is selected only if its entire UTC interval falls inside the recorded
measurement bounds. Reversed UTC queries are flagged and excluded from that
selection; backward timestamp transitions and all input samples remain recorded.
Temperature, clock, power and utilization summaries weight valid samples equally,
not elapsed time; missing optional readings remain unavailable.

The analyzer flags UTC/monotonic differences greater than max(0.1 seconds, 1% of
elapsed). This is an explicit diagnostic chosen for offline analysis, not a
predeclared experimental acceptance threshold or excuse to drop runs. It does
not correct rates, remove inconvenient trials, infer the clock discrepancy's
cause, or certify telemetry alignment. Sample extrema are not continuous extrema;
absence of a sampled dip does not prove absence of throttling.

The supplied campaign 002 has UTC intervals 3.47–3.74 seconds shorter than the
recorded monotonic intervals and five reversed UTC query intervals. Any thermal
interpretation remains provisional. Future collection needs shared monotonic
boundaries for both training and telemetry plus a clock diagnostic. Preserve
campaign 002 and do not silently retrofit new timestamps. These records support
an initial descriptive throughput check, not a final accuracy or scheduling claim.

The full proposal still requires goodput/statistical-efficiency measurements,
GPU/memory modeling, uncertainty-aware decisions, independent workloads/traces,
named baselines, Kubernetes/PyTorch Distributed execution and physical heterogeneous
multi-node evaluation. A near-flat CPU curve for ResNet18/CIFAR10 does not establish
a useful model for CPU-sensitive workloads. Holdout results must not tune this
model and then be reused as independent evaluation.

## New timing mode after f220442

New plans explicitly declare `perf_counter_ns_v1`; the analyzer validates ordered
monotonic query/training readings and matching clock identities, and selects
queries using those readings even if UTC reverses. New-format data cannot fall
back to UTC selection when monotonic metadata is missing. Legacy plans retain
their five archived source hashes and approximate UTC selection, using the
explicit archived source-root option after collector changes. The 002 results
above are historical; no timestamps or rates are repaired by this upgrade.
See [shared-clock-timing.md](shared-clock-timing.md) for the probe and limitations.

The RAW-reference continuation after `a7d680b` adds `monotonic_raw_ns_v1` and
reports each plan's timing mode. New-mode elapsed checks and query containment
use RAW capture boundaries, without rescaling old reports. Both historical
formats retain their original timing semantics; see `raw-clock-timing.md`.
