"""Check retained Synergy progress evidence and declare the common-runner mapping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flexfrag.experiments.synergy_progress_parity import check_synergy_progress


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
        raise ValueError("output must be new and outside retained native evidence")
    report = check_synergy_progress(args.native_directory, args.fixture, args.lock)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
    print(
        f"Native/ported progress: PASSED ({report['case_count']} cases; "
        f"{report['snapshot_count']} snapshots)"
    )
    print(
        "Declared TUNE branches only; allocation and full scheduler parity unverified."
    )
    print("Common comparisons must use shared continuous progress for all policies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
