# Executing the native FGD score helper

This fixture executes `calculateGpuShareFragExtendScore` inside the original
ATC23 Go package at commit `aceb78941f089eb7f9380c03c472e4c2e78cdbc9`.
It does not contain a Python reimplementation of FGD. The test is injected using
a Go source overlay; the locked upstream checkout stays unchanged and is audited
before and after execution.

This is a native score/device-selection fixture. It does not execute the full
Kubernetes scheduling/filtering/binding pipeline, implement a FlexFrag FGD
adapter, validate JCT, or establish complete baseline parity.

## Independently calculable inputs

All eight cases use a historical demand distribution containing one pod type:
1000 millicores CPU and 500 milli-GPU on one device, with probability 1.
The arriving pod requests 1000 millicores CPU. Resources are synthetic; no
measured throughput, GPU training or quota holdout is used.

For CPU-sufficient nodes, a free GPU fragment smaller than 500 milli-GPU cannot
serve that historical type. FGD compares expected fragmentation before and after
placement. At this revision, delta D is transformed to integer node score
`floor(100 / (1 + exp(-D / 1000)))`, with D measured in milli-GPU. Scoring uses
integer-transformed scores; equal device scores keep the first feasible index.

| Case | Free GPU amounts | Free CPU | Arriving GPU request | Expected score | Device IDs |
| --- | --- | ---: | --- | ---: | --- |
| preserve-large-slot | 500, 1000 | 4000 | 250 on one device | 50 | 1 |
| consume-unusable-fragment | 250, 1000 | 4000 | 250 on one device | 56 | 0 |
| equal-score-first-device | 1000, 1000 | 4000 | 250 on one device | 50 | 0 |
| cpu-exhaustion | 1000, 500 | 1000 | 250 on one device | 22 | 0 |
| cpu-headroom | 1000, 500 | 4000 | 250 on one device | 50 | 0 |
| exclusive-two-devices | 500, 1000, 1000 | 4000 | 1000 on each of two devices | 50 | 1-2 |
| candidate-small-slot | 500 | 4000 | 250 on one device | 43 | 0 |
| candidate-large-slot | 1000 | 4000 | 250 on one device | 50 | 0 |

For example, consuming the 250 fragment removes 250 units of unusable space,
so D=250 and score=56. Consuming 250 from a lone 500 slot creates an unusable
250 fragment, so D=-250 and score=43. In the CPU-exhaustion case no CPU remains
for the historical pod type; all 1250 units of remaining free GPU become
fragmentation, giving D=-1250 and score=22.

The last two cases establish a strict candidate-score preference only. They do
not invoke Kubernetes node selection or its inter-node tie-breaking. All fixture
placements are feasible by construction; scoring is not an admission filter.
The test also asserts that scoring leaves the input resource state unchanged.

## Compiler and execution

The fixture is tested with the pinned Linux x86-64 Go 1.20.14 toolchain. This
compiler is isolated from the Python GPU environment and the operating system.
The installer downloads the official archive and verifies SHA256:

`ff445e48af27f93f66bd949ae060d97991c83e11289009d311f25426258f9c44`

Source: https://go.dev/dl/go1.20.14.linux-amd64.tar.gz
Release checksums: https://go.dev/dl/?mode=json&include=all

From the repository root:

```bash
python setup/install_fgd_go.py \
  --destination "$HOME/.local/opt/flexfrag-go1.20.14"
```

The destination must be new. No sudo or global Go configuration is needed. The
archive is about 100 MB; the unpacked compiler requires additional disk space.
The first native compilation may take several minutes. Compilation uses one
package build at a time and Go execution parallelism of two to limit resource usage.

Then, from `flexfrag/`:

```bash
python -m flexfrag.cli.probe_fgd_native \
  --lock ../setup/upstream-baselines.lock.json \
  --checkout "$HOME/flexfrag-upstreams-001/fgd" \
  --fixture ../setup/native-fgd/flexfrag_native_fixture_test.go \
  --go-binary "$HOME/.local/opt/flexfrag-go1.20.14/bin/go" \
  --run-directory ../results/native-fgd-fixture-001
```

The run directory must be new. The runner validates the reviewed FGD source and
compiler version before creating it. Go compilation uses the upstream vendored
dependencies with module proxy/checksum downloads disabled. It creates a reusable
`fgd-go-build-cache` beside the run directory; `-count=1` ensures test execution
is not served from the test-result cache. Vet and unrelated tests are excluded.
No cluster credentials or GPU are required by the fixture.

## Evidence and limits

The runner retains the injected fixture, overlay mapping, Go JSON output,
stderr, and `execution.json`. The report records compiler/fixture/runner hashes,
locked commit, source audit results, command, log hashes and observed cases.
The parser reconstructs log lines split across Go JSON output records. A
nonzero exit, incomplete result, wrong score/device or changed source prevents a
successful report. Failed execution retains its logs. A timeout is 1200 seconds.

A successful report explicitly distinguishes:

```json
{
  "native_score_helper_executed": true,
  "hand_computed_oracles_passed": true,
  "native_kubernetes_scheduler_executed": false,
  "flexfrag_adapter_parity_verified": false,
  "ready_for_comparison": false
}
```

These eight cases provide bounded native behavior evidence. They are not a proof
for all workloads or all score ties. The next step is a constrained FlexFrag
placement adapter checked against these native observations, including explicit
handling of unsupported memory/gang/transition behavior. Only after common-wrapper
arrival/completion and multi-job work conservation are validated should this
baseline enter end-to-end scheduler comparisons. Published-result reproduction
and heterogeneous/memory-sensitive claims remain separate requirements.

Native source:
https://github.com/hkust-adsl/kubernetes-scheduler-simulator/blob/aceb78941f089eb7f9380c03c472e4c2e78cdbc9/pkg/simulator/plugin/fgd_score.go
