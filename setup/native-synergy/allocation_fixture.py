"""Isolated driver of original Synergy Cluster/Job methods; no ported algorithm."""

import argparse
import collections
import collections.abc
import hashlib
import json
import sys
import types
from pathlib import Path


class DisabledNUMA(types.ModuleType):
    """Fail if the simulation unexpectedly attempts a deployment NUMA operation."""

    access_count = 0

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self.access_count += 1
        raise RuntimeError("NUMA is disabled in this fixture: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.checkout.resolve()
    directory = args.output.resolve().parent
    # Do not read the upstream repository's tracked legacy bytecode.
    sys.pycache_prefix = str(directory / "unused-bytecode-cache")
    sys.dont_write_bytecode = True
    mapping_alias = not hasattr(collections, "Mapping")
    if mapping_alias:
        collections.Mapping = collections.abc.Mapping
    disabled_numa = DisabledNUMA("numa")
    sys.modules["numa"] = disabled_numa
    sys.path.insert(0, str(root / "simulator"))

    import numpy as np
    from jobs.job import Job
    from resources.cluster import AllocationStrategy, Cluster

    if sys.version_info[:2] != (3, 10) or np.__version__ != "2.2.6":
        raise RuntimeError("fixture requires Python 3.10 and numpy 2.2.6")
    inputs = json.loads(args.cases.read_text())
    config = directory / "cluster.ini"
    config.write_text(
        "[CLUSTER]\nracks=1\nservers_per_rack=1\ngpus_per_server=2\n"
        "cpus_per_server=8\ndram_per_server=400\nsspeed_per_server=200\n"
    )
    rows = []
    for case in inputs["cases"]:
        cluster = Cluster(config_file=str(config), simulate=True)
        if len(cluster.servers) != 1 or cluster.servers[0].numa_aware:
            raise RuntimeError("fixture requires one server with NUMA disabled")
        jobs = {}
        for item in case["jobs"]:
            job = Job(
                job_id=item["id"],
                job_arrival_time=0,
                job_iteration_time=2,
                job_total_iteration=item["total_iterations"],
                job_gpu_demand=1,
                job_packing_penalty=1,
                job_placement_penalty=1,
                synergy_res_matrix=None,
                synergy_storage_matrix=None,
                tenant_id=0,
                job_cpu_demand=item["cpu"],
                job_mem_demand=item["memory"],
                job_sspeed_demand=50,
            )
            # Logging metadata and speedup are explicit synthetic inputs.
            job.job_model = types.SimpleNamespace(model_name="synthetic-fixture")
            job.synergy_speedup = 2
            jobs[item["id"]] = job
        states = []
        for action in case["actions"]:
            job = jobs[action["job_id"]]
            if action["operation"] == "allocate":
                success, _ = cluster.allocate(
                    cluster.get_free_gpus(),
                    1,
                    job,
                    time=action["time_s"],
                    alloc_strategy=AllocationStrategy.SYNERGY_RANDOM,
                    fair=action["fair"],
                    tune=action["tune"],
                )
                if not success:
                    raise RuntimeError("native allocation unexpectedly failed")
            elif action["operation"] == "release":
                cluster.deallocate(list(job.gpus), job)
            else:
                raise ValueError("unexpected fixture action")
            states.append(
                {
                    "jobs": [
                        {
                            "id": key,
                            "allocation": value.get_job_alloc_vector,
                            "iterations": value.job_executed_iteration,
                            "attained_time_s": value.attained_service_time,
                            "speedup": value.synergy_speedup,
                            "finished": value.is_finished(),
                            "remaining_fair_s": value.remaining_duration(fair=True),
                            "remaining_speedup_s": value.remaining_duration(fair=False),
                        }
                        for key, value in jobs.items()
                    ],
                    "available": list(cluster.servers[0].availability_stats()),
                }
            )
        rows.append({"case_id": case["case_id"], "states": states})

    modules = {}
    for name, module in sorted(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).resolve().is_relative_to(root):
            path = Path(filename).resolve()
            modules[name] = {
                "path": str(path.relative_to(root)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    args.output.write_text(
        json.dumps(
            {
                "protocol": inputs["protocol"],
                "cases": rows,
                "runtime": {
                    "python": sys.version,
                    "numpy": np.__version__,
                    "isolated": bool(sys.flags.isolated),
                    "dont_write_bytecode": sys.dont_write_bytecode,
                    "mapping_alias_installed": mapping_alias,
                    "numa_guard_access_count": disabled_numa.access_count,
                    "numa_enabled": False,
                    "native_modules": modules,
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
