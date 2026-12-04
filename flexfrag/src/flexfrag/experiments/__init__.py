"""Reproducible small-instance simulation runs."""

from flexfrag.contracts import GPUPairRateEstimate
from flexfrag.experiments.comparison import (
    ComparisonSuite,
    PairedPolicyDelta,
    ScenarioComparison,
    run_comparison_suite,
)
from flexfrag.experiments.configuration_transfer_validation import (
    CpuTransferValidationSummary,
    validate_cpu_profiles_against_holdout,
)
from flexfrag.experiments.fixed_work_profiles import (
    FixedWorkObservation,
    calibrate_fixed_work_job,
)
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
from flexfrag.experiments.performance_model import (
    CpuProfileModel,
    CpuProfilePrediction,
    fit_cpu_profile_model,
)
from flexfrag.experiments.profile_validation import (
    ConfigurationValidationPoint,
    ConfigurationValidationSummary,
    validate_configuration_profiles_against_holdout,
)
from flexfrag.experiments.profiles import (
    ConfigurationObservation,
    DistributedStepObservation,
    RackSpanObservation,
)
from flexfrag.experiments.pruning import PruningComparison, compare_pareto_pruning
from flexfrag.experiments.replicates import (
    EmpiricalSpread,
    ReplicatePolicySummary,
    ReplicateSummary,
    summarize_replicates,
)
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
    "FixedWorkObservation",
    "calibrate_fixed_work_job",
    "BoundedOracleComparison",
    "ConfigurationObservation",
    "ConfigurationValidationPoint",
    "ConfigurationValidationSummary",
    "ComparisonSuite",
    "CpuProfileModel",
    "CpuProfilePrediction",
    "CpuTransferValidationSummary",
    "DistributedStepObservation",
    "DistributedTimingValidationPoint",
    "DistributedTimingValidationSummary",
    "ExperimentResult",
    "ExperimentScenario",
    "EmpiricalSpread",
    "FragmentationValidationPoint",
    "FragmentationValidationSummary",
    "GPUPairObservation",
    "GPUPairRateEstimate",
    "PruningComparison",
    "PlacementRateObservation",
    "PairedPolicyDelta",
    "RackSpanObservation",
    "RackSpanValidationPoint",
    "RackSpanValidationSummary",
    "ReplicatePolicySummary",
    "ReplicateSummary",
    "SensitivityPoint",
    "ScenarioComparison",
    "SensitivityResult",
    "compare_bounded_to_oracle",
    "compare_pareto_pruning",
    "fit_cpu_profile_model",
    "run_experiment",
    "run_comparison_suite",
    "run_scenario",
    "run_weight_sweep",
    "summarize_gpu_pair_observations",
    "summarize_replicates",
    "validate_fragmentation_against_holdout",
    "validate_distributed_timing_against_holdout",
    "validate_configuration_profiles_against_holdout",
    "validate_cpu_profiles_against_holdout",
    "validate_rack_span_rates_against_holdout",
    "validate_rack_span_transfer_against_holdout",
]
