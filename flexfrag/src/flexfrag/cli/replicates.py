from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from flexfrag.experiments.comparison import ComparisonSuite
from flexfrag.experiments.replicates import summarize_replicates


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize paired deltas for explicitly selected repeats."
    )
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--scenario-ids", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    suite = ComparisonSuite.model_validate_json(
        args.comparison.read_text(encoding="utf-8")
    )
    summary = summarize_replicates(suite, args.scenario_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
