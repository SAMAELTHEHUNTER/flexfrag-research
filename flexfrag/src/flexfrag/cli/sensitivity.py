from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments.sensitivity import run_weight_sweep


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sweep one objective weight on a fixed FlexFrag scenario."
    )
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policy", choices=("reference", "bounded", "milp"),
        default="reference",
    )
    parser.add_argument(
        "--weight", required=True,
        choices=(
            "fragmentation_weight", "transition_weight", "pending_wait_weight"
        ),
    )
    parser.add_argument("--value", action="append", type=float, required=True)
    args = parser.parse_args(argv)

    scenario = load_scenario(args.scenario)
    summary = run_weight_sweep(
        scenario, args.policy, args.weight, args.value
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        summary.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
