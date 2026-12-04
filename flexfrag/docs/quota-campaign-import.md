# Importing the reviewed CPU-quota campaign

This importer bridges the real RTX4050 throughput measurements and the explicit
fixed-work simulator. It supports the frozen `rtx4050-cpu-quota-campaign-001`
protocol recorded at measurement revision `6a77dee`. It starts no GPU training.
It is deliberately not a generic importer for future experimental protocols.

## Evidence boundary

The archive contains twelve serial measurements: quotas 1, 2, 3 and 4 CPU
 equivalents, each repeated with seeds 0, 1 and 2. CPU time is controlled by an
aggregate cgroup quota with a 100 ms period, inside affinity `0,2,4,6`.
This does not reserve exclusive physical cores. The 4096 MiB host-memory cap and
zero swap are held fixed; the cap is not a measured memory requirement.
The GPU is a full NVIDIA GeForce RTX 4050 Laptop GPU. Batch 32, workers 2,
FP32, optimizer, dataset and training windows remain fixed.

The importer checks manifest coverage and digests, the reviewed runner digest,
run order and role assignments, clean recorded Git revision, source fingerprints,
invocation arguments, runtime consistency, actual cgroup limits and ancestors,
counter arithmetic, no memory-max/OOM events, throughput arithmetic, shared RAW
clock identity and conservative telemetry containment. It also checks UTC labels
against their captured readings. Six original measurement and telemetry source
files must match local bytes; unrelated simulator changes are allowed.
Fingerprints establish consistency, not authenticity or scientific validity.

`catalog.json` retains all twelve records and the measurement domain: GPU,
CPU mask/topology, resource controls, training settings, software/runtime,
kernel and timing mode. A canonical digest identifies this domain. The catalog
also retains measurement boot/clock context, source revision and hashes, archive
and per-profile digests. These observations must not be transferred silently to
another GPU, workload, memory budget or software stack.

## Training and holdout separation

Only the six quota-1/quota-4 training observations are exported as simulator
`FixedWorkObservation` records in `training-profiles.jsonl`.
`holdout-profiles.jsonl` preserves the six quota-2/quota-3 observations with explicit
roles and resource metadata. They are intentionally incompatible with the generic
calibration input contract. No quota-2/quota-3 candidate appears in the generated
scenario. Deliberate manual transformation could bypass this boundary; that would
be a new calibration decision and would consume the old holdout.

The audit report preserves the predeclared linear interpolation test: held-out
MAPE **11.217322%**, nearest-CPU baseline **11.287949%** for the supplied archive.
This small difference does not establish a useful predictive advantage. Changing
the model after inspecting these outcomes requires a new independent test set.

## Run

From `flexfrag/`, after applying and checking the patch:

```bash
python -m flexfrag.cli.import_quota_campaign \
  /mnt/c/Users/Vertex/Downloads/FlexFrag_cpu_quota_campaign_001.zip \
  --output-dir ../results/imports/rtx4050-cpu-quota-001

python -m flexfrag.cli.compare \
  ../results/imports/rtx4050-cpu-quota-001/calibration-solo.yaml \
  --policies fifo reference bounded milp best_fit noop \
  --output ../results/imports/rtx4050-cpu-quota-001/comparison.json
```

The output directory must be new. Invalid evidence is rejected before creating it.
`import-status.json` is written last and contains digests of the five output
artifacts plus importer/auditor source digests. A failed disk write can leave a
partial directory without this success marker; do not treat it as a valid import.
If measurement code changes later, `--measurement-source-root` may point to a
separate checkout of the original six files. There is no source-check bypass.

`calibration-solo.yaml` is a one-job, full-GPU, 5000-step calibration illustration.
It contains the two measured training configurations and six training profiles;
rates are their arithmetic means. It uses a declared resource-budget envelope,
not an inferred physical cluster capacity. The job preserves batch 32, so its work
is 160000 processed samples. Learning goodput stays null. Fragmentation and
transition weights are explicitly zero for this illustration. Differences among
policies on this constructed scenario are not independent scheduler validation,
co-location evidence or proof of cluster-scale benefit.

## Clock and research limits

The measurement RAW windows are internally consistent. On this campaign, RAW
elapsed time exceeds `perf_counter` by approximately 2.85–5.13 percent. Physical
clock accuracy and thermal stationarity remain uncertified. The importer does not
rescale the data or certify clocks. Before new physical measurements, repeat the
Windows-host versus WSL-RAW clock comparison on the current kernel and boot.
Resource counter deltas cover their complete before/after snapshot interval,
which is not necessarily the measured training window alone.

The thesis target remains integrated scheduling across GPU type/count/share,
CPU, memory, batch, placement and fragmentation. This import closes the evidence
transport step only. Next: align baseline adapters under the same fixed-work
semantics and verify multi-job completion accounting. Then specify fresh
validation for any revised performance model; additional hardware dimensions and
multi-node simulation must retain their measured/assumed distinction. Statistical
efficiency is still unmeasured, so fixed-work throughput must not be relabelled
learning goodput.
