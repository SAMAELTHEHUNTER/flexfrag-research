"""Audit and import the frozen RTX4050 quota-001 evidence; starts no training."""

from __future__ import annotations

import argparse
from pathlib import Path

from flexfrag.experiments.quota_import import import_quota_archive


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--measurement-source-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="directory containing the six original measurement/telemetry source files",
    )
    args = parser.parse_args(argv)
    catalog = import_quota_archive(
        args.archive, args.output_dir, args.measurement_source_root
    )
    print(args.output_dir / "catalog.json")
    print(f"Imported {len(catalog.records)} records: 6 training, 6 holdout.")
    print("Calibration replay only. Physical clock accuracy remains uncertified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
