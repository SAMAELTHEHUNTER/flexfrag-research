from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments.comparison import (
    PolicyName,
    run_comparison_suite,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare policies across validated fixed-horizon scenarios."
    )
    parser.add_argument("scenarios", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=(
            "reference",
            "bounded",
            "milp",
            "fifo",
            "best_fit",
            "noop",
            "fgd_fifo_adapter",
            "synergy_tune_adapter",
            "sia_rigid_adapter",
        ),
        default=("reference", "bounded", "fifo", "best_fit", "noop"),
    )
    parser.add_argument(
        "--baseline",
        choices=(
            "reference",
            "bounded",
            "milp",
            "fifo",
            "best_fit",
            "noop",
            "fgd_fifo_adapter",
            "synergy_tune_adapter",
            "sia_rigid_adapter",
        ),
        default="fifo",
    )
    args = parser.parse_args(argv)
    suite = run_comparison_suite(
        tuple(load_scenario(path) for path in args.scenarios),
        cast(tuple[PolicyName, ...], tuple(args.policies)),
        baseline_policy=cast(PolicyName, args.baseline),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(suite.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
