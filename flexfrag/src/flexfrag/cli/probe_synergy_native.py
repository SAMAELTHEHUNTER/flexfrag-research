"""Check pinned Synergy Cluster/Job allocation and progress; no GPU training."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.synergy_native import run_synergy_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_synergy_fixture(
        args.lock, args.checkout, args.fixture, args.run_directory
    )
    print(args.run_directory / "execution.json")
    print(
        f"Native allocation/progress oracles: PASSED ({report['case_count']} cases; "
        f"{report['snapshot_count']} snapshots)"
    )
    print(
        "Component fixture only; full scheduler and adapter parity remain unverified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
