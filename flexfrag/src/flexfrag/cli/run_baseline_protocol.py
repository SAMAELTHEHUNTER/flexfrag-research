from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from flexfrag.experiments.baseline_protocol import execute_protocol


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run frozen synthetic baseline integration comparisons; no GPU."
    )
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = execute_protocol(
        args.protocol, Path(__file__).resolve().parents[3], args.output_dir
    )
    print(args.output_dir / "report.json")
    print(
        f"Required policy runs: {report['required_policy_runs']}; "
        "expected cross-domain rejections: "
        f"{report['expected_cross_domain_rejections']}"
    )
    print("Synthetic integration only; no aggregate ranking or physical claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
