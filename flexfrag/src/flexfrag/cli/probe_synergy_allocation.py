"""Run frozen native/ported one-server Synergy allocation checks; no GPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.synergy_allocation_grid import run_allocation_grid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--native-reference", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_allocation_grid(
        args.lock,
        args.checkout,
        args.fixture,
        args.native_reference,
        args.run_directory,
    )
    print(args.run_directory / "execution.json")
    print(
        "Previous native allocation oracles: PASSED "
        f"({report['reference_case_count']} cases)"
    )
    print(
        f"Frozen allocation/progress grid: PASSED ({report['case_count']} cases; "
        f"{report['snapshot_count']} snapshots)"
    )
    print("One-server components only; full scheduler/common policy remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
