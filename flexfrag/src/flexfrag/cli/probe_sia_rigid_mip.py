"""Check native Sia rigid optimization/placement against exhaustive small oracles."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.sia_rigid_native import run_rigid_mip_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--python-binary", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_rigid_mip_fixture(
        args.lock, args.checkout, args.fixture, args.python_binary, args.run_directory
    )
    print(args.run_directory / "execution.json")
    print(f"Native Sia rigid MIP/placement: PASSED ({report['case_count']} cases)")
    print("Exhaustive objective and per-node GPU capacity checks: PASSED")
    print("Rigid snapshots only; adaptive jobs and common adapter unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
