"""Run the reviewed native FGD helper fixture; not a training-policy benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.fgd_native import run_fgd_fixture


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--go-binary", type=Path, required=True)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_fgd_fixture(
        args.lock, args.checkout, args.fixture, args.go_binary, args.run_directory
    )
    print(args.run_directory / "execution.json")
    print(f"Native FGD score/device oracles: PASSED ({len(report['cases'])} cases)")
    print("Full scheduler execution and adapter parity remain unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
