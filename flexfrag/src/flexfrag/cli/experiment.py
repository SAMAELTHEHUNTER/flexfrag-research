from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]

from flexfrag.experiments import (
    ExperimentScenario,
    run_scenario,
)


def load_scenario(path: Path) -> ExperimentScenario:
    """Load and validate one YAML experiment scenario."""

    contents = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExperimentScenario.model_validate(contents)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a fixed-horizon FlexFrag scenario."
    )
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--policy",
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
            "both",
            "all",
        ),
        default="all",
    )
    args = parser.parse_args(argv)

    scenario = load_scenario(args.scenario)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def write_result(
        policy_name: Literal[
            "reference",
            "bounded",
            "milp",
            "fifo",
            "best_fit",
            "noop",
            "fgd_fifo_adapter",
            "synergy_tune_adapter",
            "sia_rigid_adapter",
        ],
    ) -> None:
        result = run_scenario(scenario, policy_name)
        destination = args.output_dir / f"{scenario.scenario_id}-{policy_name}.json"
        payload = {
            "scenario": scenario.model_dump(mode="json"),
            "result": result.model_dump(mode="json"),
        }
        destination.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(destination)

    if args.policy in ("reference", "both", "all"):
        write_result("reference")
    if args.policy == "bounded":
        write_result("bounded")
    if args.policy == "fgd_fifo_adapter":
        write_result("fgd_fifo_adapter")
    if args.policy == "synergy_tune_adapter":
        write_result("synergy_tune_adapter")
    if args.policy == "sia_rigid_adapter":
        write_result("sia_rigid_adapter")
    if args.policy == "milp":
        write_result("milp")
    if args.policy in ("fifo", "all"):
        write_result("fifo")
    if args.policy in ("best_fit", "all"):
        write_result("best_fit")
    if args.policy in ("noop", "both", "all"):
        write_result("noop")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
