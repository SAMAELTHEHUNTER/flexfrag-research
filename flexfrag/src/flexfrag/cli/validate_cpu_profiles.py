from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from flexfrag.contracts import JobSpec
from flexfrag.experiments.configuration_transfer_validation import (
    validate_cpu_profiles_against_holdout,
)
from flexfrag.experiments.profiles import ConfigurationObservation


def load_observations(path: Path) -> tuple[ConfigurationObservation, ...]:
    observations = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            observations.append(ConfigurationObservation.model_validate_json(line))
        except ValueError as error:
            raise ValueError(
                f"{path}:{number}: invalid configuration observation"
            ) from error
    return tuple(observations)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate CPU interpolation on unmeasured resource configurations."
    )
    parser.add_argument(
        "job", type=Path, help="JobSpec JSON with candidate configurations"
    )
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in {
        args.job.resolve(),
        args.training.resolve(),
        args.holdout.resolve(),
    }:
        raise ValueError("output must not overwrite an input file")
    summary = validate_cpu_profiles_against_holdout(
        JobSpec.model_validate_json(args.job.read_text(encoding="utf-8")),
        load_observations(args.training),
        load_observations(args.holdout),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
