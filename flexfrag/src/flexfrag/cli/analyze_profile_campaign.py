from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from flexfrag.experiments.campaign_analysis import analyze_campaign


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a completed affinity campaign.")
    parser.add_argument("campaign", type=Path)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="archived src/flexfrag directory; default current package",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.campaign.resolve()):
        raise ValueError("write analysis outside the immutable campaign directory")
    report = analyze_campaign(args.campaign, args.source_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)
    print(f"Integrity checks: {report['integrity_checks']}")
    print(f"Timing mode: {report['timing_mode']}")
    print(f"Timing alignment warnings: {len(report['warnings'])}")
    validation = report["holdout_validation"]
    print(f"Holdout throughput MAPE: {validation['mape_percent']:.6f}%")
    print(
        "Nearest-CPU baseline MAPE: "
        f"{validation['nearest_cpu_baseline_mape_percent']:.6f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
