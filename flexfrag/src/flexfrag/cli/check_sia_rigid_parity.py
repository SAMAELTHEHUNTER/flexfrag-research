"""Check the bounded rigid decision port against retained native Sia evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flexfrag.experiments.sia_rigid_parity import check_rigid_port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_directory", type=Path)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.resolve().is_relative_to(
        args.native_directory.resolve()
    ):
        raise ValueError("output must be new and outside native evidence")
    report = check_rigid_port(args.native_directory, args.fixture, args.lock)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(args.output)
    print(
        "Bounded/native Sia rigid decision parity: PASSED "
        f"({report['case_count']} cases)"
    )
    print(
        "Recorded components only; full scheduler parity remains unverified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
