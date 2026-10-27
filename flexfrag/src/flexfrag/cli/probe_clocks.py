from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from flexfrag.cli.profile_training import command_output
from flexfrag.experiments import clock_measurement


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare WSL/Linux clocks without CUDA."
    )
    parser.add_argument("--samples", type=int, default=31)
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("use a new output file; previous probes are retained")
    print(
        f"Collecting {args.samples} clock readings; no training is started.", flush=True
    )
    report = clock_measurement.probe_clocks(args.samples, args.interval_s)
    report["environment"] = {
        "python": sys.version,
        "kernel": platform.release(),
        "git_head": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--porcelain"]),
        "source_sha256": hashlib.sha256(
            Path(clock_measurement.__file__).read_bytes()
        ).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(args.output)
    print(
        "Shared clock identity available: "
        f"{report['clock_context']['shared_context_available']}"
    )
    print(
        json.dumps(
            {k: v for k, v in report["comparison"].items() if k != "intervals"},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
