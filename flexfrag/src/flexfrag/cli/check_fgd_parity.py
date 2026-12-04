"""Check eight retained native FGD cases against the constrained score adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from flexfrag.experiments.fgd_parity import verify_fgd_parity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_directory", type=Path)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = verify_fgd_parity(args.native_directory, args.fixture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    print(
        f"Python/native FGD score-device parity: PASSED ({report['case_count']} cases)"
    )
    print("Scope: recorded component cases; full scheduler parity remains unverified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
