"""Reproducible small-instance simulation runs."""

from flexfrag.contracts import GPUPairRateEstimate
from flexfrag.experiments.fragmentation_validation import (
    FragmentationValidationPoint,
    FragmentationValidationSummary,
    validate_fragmentation_against_holdout,
)
from flexfrag.experiments.interference import (
    GPUPairObservation,
    summarize_gpu_pair_observations,
)
from flexfrag.experiments.optimality import (
    BoundedOracleComparison,
    compare_bounded_to_oracle,
)
from flexfrag.experiments.profiles import (
    ConfigurationObservation,
    DistributedStepObservation,
    RackSpanObservation,
)
from flexfrag.experiments.pruning import PruningComparison, compare_pareto_pruning
from flexfrag.experiments.runner import ExperimentResult, run_experiment
from flexfrag.experiments.scenario import ExperimentScenario, run_scenario
from flexfrag.experiments.sensitivity import (
    SensitivityPoint,
    SensitivityResult,
    run_weight_sweep,
)
from flexfrag.experiments.timing_validation import (
    DistributedTimingValidationPoint,
    DistributedTimingValidationSummary,
    PlacementRateObservation,
    validate_distributed_timing_against_holdout,
)
from flexfrag.experiments.topology_validation import (
    RackSpanValidationPoint,
    RackSpanValidationSummary,
    validate_rack_span_rates_against_holdout,
    validate_rack_span_transfer_against_holdout,
)

__all__ = [
    "BoundedOracleComparison",
    "ConfigurationObservation",
    "DistributedStepObservation",
    "DistributedTimingValidationPoint",
    "DistributedTimingValidationSummary",
    "ExperimentResult",
    "ExperimentScenario",
    "FragmentationValidationPoint",
    "FragmentationValidationSummary",
    "GPUPairObservation",
    "GPUPairRateEstimate",
    "PruningComparison",
    "PlacementRateObservation",
    "RackSpanObservation",
    "RackSpanValidationPoint",
    "RackSpanValidationSummary",
    "SensitivityPoint",
    "SensitivityResult",
    "compare_bounded_to_oracle",
    "compare_pareto_pruning",
    "run_experiment",
    "run_scenario",
    "run_weight_sweep",
    "summarize_gpu_pair_observations",
    "validate_fragmentation_against_holdout",
    "validate_distributed_timing_against_holdout",
    "validate_rack_span_rates_against_holdout",
    "validate_rack_span_transfer_against_holdout",
]
