"""Check native Sia fixed-batch/normalization components in a dedicated venv."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.sia_fixed_batch import run_sia_batch_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--python-binary", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_sia_batch_fixture(
        args.lock, args.checkout, args.fixture, args.python_binary, args.run_directory
    )
    print(args.run_directory / "execution.json")
    print(
        f"Native Sia batch/normalization oracles: PASSED ({report['case_count']} cases)"
    )
    print(
        f"Exact preserved-batch cases: {report['eligible_case_count']}/"
        f"{report['case_count']}"
    )
    print(
        "Synthetic model only; full scheduler and measured learning goodput unverified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
