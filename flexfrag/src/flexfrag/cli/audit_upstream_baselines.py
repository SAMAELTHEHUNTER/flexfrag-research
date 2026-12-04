"""Verify upstream sources; optionally fetch exact commits into a new directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.upstream_baselines import (
    audit_baseline_sources,
    fetch_locked_sources,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="fetch exact commits; checkout root must not exist",
    )
    args = parser.parse_args(argv)
    if args.fetch:
        fetch_locked_sources(args.lock, args.checkout_root)
    report = audit_baseline_sources(args.lock, args.checkout_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2) + "\n")
    for check in report.baselines:
        outcome = "PASSED" if check.source_integrity_passed else "FAILED"
        print(
            f"{check.baseline_id}: {outcome}; "
            f"{check.verified_file_count} source files verified"
        )
        for error in check.errors:
            print("  " + error)
    print("Source audit only: native execution and decision parity are not verified.")
    print(args.output)
    return 0 if report.all_sources_verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
