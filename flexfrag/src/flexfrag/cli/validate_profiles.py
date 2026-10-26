from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from flexfrag.cli.experiment import load_scenario
from flexfrag.experiments.profile_validation import (
    validate_configuration_profiles_against_holdout,
)
from flexfrag.experiments.profiles import ConfigurationObservation


def load_holdout(path: Path) -> tuple[ConfigurationObservation, ...]:
    """Read independently supplied exact-configuration observations."""
    observations = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            observations.append(
                ConfigurationObservation.model_validate(json.loads(line))
            )
        except ValueError as error:
            raise ValueError(
                f"{path}:{line_number}: invalid holdout observation: {error}"
            ) from error
    return tuple(observations)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate exact configuration profile rates on held-out runs."
    )
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    scenario = load_scenario(args.scenario)
    job = next(
        (event.job for event in scenario.submissions
         if event.job.job_id == args.job_id),
        None,
    )
    if job is None:
        raise ValueError("job must be submitted in the scenario")
    training = tuple(
        item for item in scenario.profiles if item.job_id == args.job_id
    )
    summary = validate_configuration_profiles_against_holdout(
        job, training, load_holdout(args.holdout)
    )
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
