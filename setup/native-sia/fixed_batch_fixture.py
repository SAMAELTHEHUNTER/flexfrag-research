"""Original Sia goodput/speedup components with synthetic model inputs only."""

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
    expected = {
        "numpy": "1.23.5",
        "scipy": "1.10.1",
        "autograd": "1.6.2",
        "future": "1.0.0",
    }
    versions = {name: importlib.metadata.version(name) for name in expected}
    if sys.version_info[:2] != (3, 10) or versions != expected:
        raise RuntimeError("use the dedicated pinned Sia Python 3.10 environment")
    sys.path.insert(0, str(root / "sia-simulator"))
    import numpy as np
    from goodput import GoodputFunction, GradParams, PerfParams
    from speedup import UncachedSpeedupFunction

    inputs = json.loads(args.cases.read_bytes())
    rows = []
    for case in inputs["cases"]:
        model = GoodputFunction(
            PerfParams(1, 0, 1, 0, 1, 0, 1),
            GradParams(*case["grad_params"]),
            case["batch"],
        )
        options = dict(
            max_batch_size=case["batch"],
            atomic_bsz_range=(1, case["atomic_max"]),
            accumulation=case["accumulation"],
            tune_bsz=False,
        )
        goodput, atomic, accum = model.optimize(1, case["replicas"], **options)
        effective = int(case["replicas"] * atomic * (accum + 1))
        speedup = UncachedSpeedupFunction(model, **options)
        nodes, replicas = np.array([1.0]), np.array([float(case["replicas"])])
        rows.append(
            dict(
                case_id=case["case_id"],
                atomic_batch=int(atomic),
                accumulation_steps=int(accum),
                effective_batch=effective,
                synthetic_throughput_samples_s=float(
                    model.throughput(1, case["replicas"], atomic, accum)
                ),
                synthetic_efficiency=float(model.efficiency(effective)),
                synthetic_goodput_samples_s=float(goodput),
                uncached_goodput=float(speedup.get_goodput(nodes, replicas)[0]),
                normalized_speedup=float(speedup(nodes, replicas)[0]),
            )
        )
    modules = {}
    for name in ("goodput", "speedup"):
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
                    executable=sys.executable,
                    versions=versions,
                    isolated=bool(sys.flags.isolated),
                    dont_write_bytecode=sys.dont_write_bytecode,
                    source_patches=False,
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
