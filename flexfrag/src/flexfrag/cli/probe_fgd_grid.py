"""Run a frozen 2000-case native/ported FGD component grid, without GPU training."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.fgd_grid import run_fgd_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--go-binary", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_fgd_grid(
        args.lock, args.checkout, args.fixture, args.go_binary, args.run_directory
    )
    print(args.run_directory / "execution.json")
    print(
        f"Matched: {report['matched_case_count']}/{report['case_count']}; "
        f"mismatches: {report['mismatch_count']}"
    )
    print(
        f"Native helper calls: {report['eligible_case_count']}; "
        f"infeasible precondition cases: {report['ineligible_case_count']}"
    )
    print("Component grid only; full scheduler parity remains unverified.")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
