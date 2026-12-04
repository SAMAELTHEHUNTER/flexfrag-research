from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from flexfrag.adapters import load_job_trace, scenario_from_traces
from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments.comparison import PolicyName, run_comparison_suite

POLICIES = (
    "reference",
    "bounded",
    "milp",
    "fifo",
    "best_fit",
    "noop",
    "fgd_fifo_adapter",
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare policies on normalized, separate job trace partitions."
    )
    parser.add_argument("template", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--history-source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=POLICIES,
        default=("reference", "bounded", "fifo", "best_fit", "noop"),
    )
    parser.add_argument("--baseline", choices=POLICIES, default="fifo")
    args = parser.parse_args(argv)
    if args.history.resolve() == args.evaluation.resolve():
        parser.error("history and evaluation must use separate files")

    scenario = scenario_from_traces(
        load_scenario(args.template),
        load_job_trace(args.history),
        load_job_trace(args.evaluation),
        history_source=args.history_source,
    )
    suite = run_comparison_suite(
        (scenario,),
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
