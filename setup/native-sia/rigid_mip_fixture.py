"""Call original SiaPolicy.optimize for rigid synthetic jobs, using original CBC."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.checkout.resolve()
    sys.pycache_prefix = str(args.output.resolve().parent / "unused-bytecode-cache")
    sys.dont_write_bytecode = True
    inputs = json.loads(args.cases.read_bytes())
    versions = {
        name: importlib.metadata.version(name) for name in inputs["dependency_pins"]
    }
    if sys.version_info[:2] != (3, 10) or versions != inputs["dependency_pins"]:
        raise RuntimeError("use the dedicated pinned Sia MIP Python 3.10 environment")
    sys.path.insert(0, str(root / "sia-simulator"))
    import cvxpy as cp
    import simulator_config as config
    from sia import SiaPolicy
    from utils import JobInfo, NodeInfo

    if "CBC" not in cp.installed_solvers():
        raise RuntimeError("the source's CBC solver is unavailable")
    # Declared runtime configuration, no source or method replacement.
    config.sia_solver_verbose = False
    config.sia_solver_num_threads = 1
    config.sia_solver_thresh = 0
    rows = []
    for case in inputs["cases"]:
        p = case["p"]
        policy = SiaPolicy(
            p_fairness=p,
            lambda_n=1.1 if p < 0 else -1.1,
            lambda_a=0.01 if p < 0 else -0.01,
            enable_bsz_tuning=False,
        )
        counts = case["cluster_nodes"]
        policy.populate_valid_configs(counts, {name: 4 for name in counts}, counts)
        names = list(counts)
        nodes = {
            name: {i: NodeInfo({"nvidia.com/gpu": 4}, False) for i in range(count)}
            for name, count in counts.items()
        }
        jobs, previous = {}, {}
        for item in case["jobs"]:
            limits = {name: item["gpus"] for name in names}
            job = JobInfo(
                {"nvidia.com/gpu": 1},
                None,
                0,
                item["attained_service"],
                dict(limits),
                dict(limits),
                category="rigid",
            )
            job.cluster_throughput_ratios = dict(zip(names, item["ratios"]))
            job.age = item["age"]
            job.num_restarts = item["num_restarts"]
            job.scaling_underway = item["scaling_underway"]
            jobs[item["name"]] = job
            if item["previous"] is not None:
                cluster = item["previous"]
                policy.prev_allocs_v2["rigid"][item["name"]] = names.index(cluster)
                previous[item["name"]] = (cluster, [0] * item["gpus"])
        placements = policy.optimize(jobs, nodes, previous)
        if len(policy.objective_values) != 1:
            raise RuntimeError("expected one actual native optimization per case")
        rows.append(
            dict(
                case_id=case["case_id"],
                objective=float(policy.objective_values[0]),
                placements={
                    name: [cluster, [int(i) for i in node_ids]]
                    for name, (cluster, node_ids) in placements.items()
                },
                previous_after=policy.prev_allocs_v2["rigid"],
            )
        )
    modules = {}
    for name in ("sia", "simulator_config", "utils", "goodput", "speedup"):
        path = Path(sys.modules[name].__file__).resolve()
        modules[name] = dict(
            path=str(path.relative_to(root)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    args.output.write_text(
        json.dumps(
            dict(
                protocol=inputs["protocol"],
                cases=rows,
                runtime=dict(
                    python=sys.version,
                    python_major_minor=list(sys.version_info[:2]),
                    prefix=sys.prefix,
                    versions=versions,
                    installed_solvers=cp.installed_solvers(),
                    solver="CBC",
                    isolated=bool(sys.flags.isolated),
                    dont_write_bytecode=sys.dont_write_bytecode,
                    source_patches=False,
                    solver_configuration=dict(verbose=False, threads=1, relative_gap=0),
                    native_modules=modules,
                ),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
