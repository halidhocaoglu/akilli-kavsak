"""Run-level statistics and per-scenario paired percentile bootstrap."""

from dataclasses import dataclass
import math
import json
import random
import statistics

from .contracts import (AnalysisError, Controller, Direction, ExperimentPlan, RunKey,
                        freeze_json, generate_matrix, number, to_data)
from .integrity import CompletenessReport, check_completeness, eligible_runs


@dataclass(frozen=True)
class AnalysisConfig:
    analysis_seed: int
    quantiles: tuple[float, ...] = (0.25, 0.75, 0.95)
    confidence_level: float = 0.95
    bootstrap_samples: int = 2000
    small_sample_threshold: int = 10
    group_by: tuple[str, ...] = ("controller", "scenario")
    scenario_pooling: str = "forbid"
    provenance: object = None

    def __post_init__(self):
        if type(self.analysis_seed) is not int or not 0 <= self.analysis_seed < 2**63:
            raise AnalysisError("Explicit analysis_seed in [0, 2**63) required")
        if not isinstance(self.quantiles, tuple) or any(type(q) not in (int, float) or not math.isfinite(q) or not 0 <= q <= 1 for q in self.quantiles) or len(set(self.quantiles)) != len(self.quantiles):
            raise AnalysisError("Quantiles must be distinct probabilities in [0,1]")
        number(self.confidence_level, "confidence level")
        if not 0 < self.confidence_level < 1:
            raise AnalysisError("Confidence level must be between 0 and 1")
        if type(self.bootstrap_samples) is not int or not 100 <= self.bootstrap_samples <= 100000:
            raise AnalysisError("bootstrap_samples must lie in [100, 100000]")
        if type(self.small_sample_threshold) is not int or self.small_sample_threshold < 4:
            raise AnalysisError("Small-sample warning threshold must be >=4 (three seeds always warn)")
        if not isinstance(self.group_by, tuple) or not self.group_by or any(item not in ("controller", "scenario", "seed") for item in self.group_by) or len(set(self.group_by)) != len(self.group_by):
            raise AnalysisError("Invalid grouping fields")
        if self.scenario_pooling not in ("forbid", "equal_run"):
            raise AnalysisError("Scenario pooling must be forbidden or explicit equal_run weighting")
        value = {} if self.provenance is None else self.provenance
        if not hasattr(value, "items"):
            raise AnalysisError("Analysis provenance must be an object")
        object.__setattr__(self, "provenance", freeze_json(value))


@dataclass(frozen=True)
class Quantile:
    probability: float
    value: float | None


@dataclass(frozen=True)
class DescriptiveStatistics:
    sample_count: int
    missing_count: int
    total_count: int
    mean: float | None
    median: float | None
    sample_standard_deviation: float | None
    minimum: float | None
    maximum: float | None
    quantiles: tuple[Quantile, ...]


def _quantile(ordered, q):
    if not ordered:
        return None
    h = (len(ordered) - 1) * q
    lower, upper = math.floor(h), math.ceil(h)
    if lower == upper:
        return float(ordered[lower])
    fraction = h - lower
    return math.fsum(((1 - fraction) * ordered[lower], fraction * ordered[upper]))


def describe(values, quantiles=(0.25, 0.75, 0.95)) -> DescriptiveStatistics:
    # Validate conventions even for empty input.
    config = AnalysisConfig(analysis_seed=0, quantiles=quantiles)
    source = tuple(values)
    observed = sorted(number(item, "statistical observation") for item in source if item is not None)
    n = len(observed)
    try:
        result = DescriptiveStatistics(
            n, len(source) - n, len(source), float(statistics.mean(observed)) if n else None,
            _quantile(observed, 0.5), statistics.stdev(observed) if n > 1 else None,
            float(observed[0]) if n else None, float(observed[-1]) if n else None,
            tuple(Quantile(q, _quantile(observed, q)) for q in sorted(config.quantiles)))
        for value in (result.mean, result.median, result.sample_standard_deviation,
                      result.minimum, result.maximum, *(item.value for item in result.quantiles)):
            if value is not None:
                number(value, "computed statistic")
        return result
    except (OverflowError, ValueError) as exc:
        raise AnalysisError(f"Statistic cannot be represented as finite data: {exc}") from exc


@dataclass(frozen=True)
class GroupStatistics:
    group_by: tuple[str, ...]
    group_key: tuple
    metric: str
    unit: str
    expected_runs: int
    eligible_runs: int
    unavailable_runs: int
    statistics: DescriptiveStatistics
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ComparisonSpec:
    candidate: Controller
    baseline: Controller
    metric: str

    def __post_init__(self):
        if not isinstance(self.candidate, Controller) or not isinstance(self.baseline, Controller) or self.candidate is self.baseline or not isinstance(self.metric, str) or not self.metric:
            raise AnalysisError("Comparison requires distinct typed controllers and a metric")


@dataclass(frozen=True)
class MatchedPair:
    scenario: str
    seed: int
    candidate_run_id: str
    baseline_run_id: str
    candidate_value: float
    baseline_value: float
    absolute_difference: float
    relative_improvement_percent: float | None


@dataclass(frozen=True)
class MissingPair:
    scenario: str
    seed: int
    candidate_reasons: tuple[str, ...]
    baseline_reasons: tuple[str, ...]


@dataclass(frozen=True)
class ConfidenceInterval:
    method: str
    level: float
    lower: float
    upper: float
    resamples: int
    analysis_seed: int


@dataclass(frozen=True)
class PairedComparison:
    scenario: str
    specification: ComparisonSpec
    direction: Direction
    unit: str
    matched_count: int
    relative_sample_count: int
    pairs: tuple[MatchedPair, ...]
    missing_pairs: tuple[MissingPair, ...]
    zero_denominator_seeds: tuple[int, ...]
    mean_absolute_difference: float | None
    mean_relative_improvement_percent: float | None
    absolute_confidence_interval: ConfidenceInterval | None
    relative_confidence_interval: ConfidenceInterval | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class AnalysisReport:
    plan: ExperimentPlan
    runs: tuple
    configuration: AnalysisConfig
    completeness: CompletenessReport
    aggregates: tuple[GroupStatistics, ...]
    comparisons: tuple[PairedComparison, ...]


def _bootstrap(values, config, stream):
    if len(values) < 2:
        return None
    # Dedicated local stream: no random.seed, global RNG or training state.
    rng = random.Random(f"{config.analysis_seed}|{stream}")
    try:
        means = sorted(float(statistics.mean(rng.choices(values, k=len(values))))
                       for _ in range(config.bootstrap_samples))
        alpha = (1 - config.confidence_level) / 2
        lower, upper = _quantile(means, alpha), _quantile(means, 1 - alpha)
    except (OverflowError, ValueError) as exc:
        raise AnalysisError(f"Bootstrap statistic is not representable: {exc}") from exc
    number(lower, "bootstrap lower bound"); number(upper, "bootstrap upper bound")
    return ConfidenceInterval("paired_percentile_bootstrap_of_mean", config.confidence_level,
                              lower, upper, config.bootstrap_samples, config.analysis_seed)


def analyze(plan: ExperimentPlan, results, configuration: AnalysisConfig,
            comparisons: tuple[ComparisonSpec, ...] = ()) -> AnalysisReport:
    if not isinstance(configuration, AnalysisConfig):
        raise AnalysisError("Typed AnalysisConfig required")
    if not isinstance(comparisons, tuple) or any(not isinstance(item, ComparisonSpec) for item in comparisons) or len(set(comparisons)) != len(comparisons):
        raise AnalysisError("Comparison specifications must be a distinct tuple")
    runs = tuple(sorted((plan.schema.normalize(item) for item in results),
                        key=lambda item: (item.key, item.run_id, json.dumps(to_data(item), sort_keys=True))))
    report = check_completeness(plan, runs)
    available = eligible_runs(plan, runs, report)
    if "scenario" not in configuration.group_by and len(plan.scenarios) > 1 and configuration.scenario_pooling == "forbid":
        raise AnalysisError("Heterogeneous scenario pooling requires explicit equal_run strategy")
    groups = {}
    for key in generate_matrix(plan):
        group = tuple(getattr(key, field).value if field == "controller" else getattr(key, field) for field in configuration.group_by)
        groups.setdefault(group, []).append(key)
    aggregates = []
    for group, keys in sorted(groups.items()):
        eligible_count = sum(key in available for key in keys)
        for metric in sorted(plan.schema.metrics, key=lambda item: item.name):
            values = [available[key].metrics[metric.name] if key in available else None for key in keys]
            warnings = []
            if metric.is_run_percentile:
                warnings.append("RUN_LEVEL_PERCENTILE_SUMMARIES_ARE_NOT_A_POOLED_VEHICLE_PERCENTILE")
            if "scenario" not in configuration.group_by and len(plan.scenarios) > 1:
                warnings.append("SCENARIOS_POOLED_WITH_EQUAL_RUN_WEIGHTS;MISSINGNESS_MAY_UNBALANCE_SCENARIO_WEIGHTS")
            aggregates.append(GroupStatistics(configuration.group_by, group, metric.name, metric.unit,
                                              len(keys), eligible_count, len(keys) - eligible_count,
                                              describe(values, configuration.quantiles), tuple(warnings)))
    paired = []
    metrics = {item.name: item for item in plan.schema.metrics}
    for spec in sorted(comparisons, key=lambda item: (item.candidate.value, item.baseline.value, item.metric)):
        if spec.candidate not in plan.controllers or spec.baseline not in plan.controllers or spec.metric not in metrics:
            raise AnalysisError("Comparison is not in experiment plan/schema")
        metric = metrics[spec.metric]
        for scenario in sorted(plan.scenarios):
            pairs, missing, zero = [], [], []
            for seed in sorted(plan.seeds):
                keys = (RunKey(scenario, seed, spec.candidate), RunKey(scenario, seed, spec.baseline))
                reasons = []
                for key in keys:
                    if key not in available:
                        details = tuple(sorted({issue.code + ":" + issue.detail for issue in report.issues if issue.key == key}))
                        reasons.append(details or ("RUN_UNAVAILABLE",))
                    elif available[key].metrics[metric.name] is None:
                        reasons.append(("MISSING_METRIC:" + metric.name,))
                    else:
                        reasons.append(())
                if any(reasons):
                    missing.append(MissingPair(scenario, seed, *reasons))
                    continue
                candidate, baseline = (available[key] for key in keys)
                a, b = candidate.metrics[metric.name], baseline.metrics[metric.name]
                difference = number(a - b, "paired difference")
                improvement = None
                if b == 0:
                    zero.append(seed)
                else:
                    improvement = number((1 if metric.direction is Direction.HIGHER else -1) * difference / abs(b) * 100,
                                         "relative improvement")
                pairs.append(MatchedPair(scenario, seed, candidate.run_id, baseline.run_id, float(a), float(b), difference, improvement))
            differences = [item.absolute_difference for item in pairs]
            percentages = [item.relative_improvement_percent for item in pairs if item.relative_improvement_percent is not None]
            warnings = ["EXPLORATORY_INTERVALS_NOT_SIGNIFICANCE_OR_CAUSAL_CLAIMS"]
            if len(pairs) < configuration.small_sample_threshold:
                warnings.append(f"SMALL_PAIRED_SAMPLE:n={len(pairs)}")
            if len(percentages) != len(pairs) and len(percentages) < configuration.small_sample_threshold:
                warnings.append(f"SMALL_RELATIVE_SAMPLE:n={len(percentages)}")
            if zero:
                warnings.append("ZERO_BASELINE_PERCENTAGES_UNDEFINED;RELATIVE_STATISTICS_USE_NONZERO_BASELINE_SUBSET")
            if len(differences) < 2 or len(percentages) < 2:
                warnings.append("CONFIDENCE_INTERVAL_UNAVAILABLE_FOR_FEWER_THAN_TWO_PAIRS")
            # Stable stream labels avoid dependence on scenario/input iteration order.
            stream = repr((plan.experiment_id, scenario, spec.candidate.value, spec.baseline.value, spec.metric))
            paired.append(PairedComparison(
                scenario, spec, metric.direction, metric.unit, len(pairs), len(percentages), tuple(pairs), tuple(missing), tuple(zero),
                describe(differences, ()).mean, describe(percentages, ()).mean,
                _bootstrap(differences, configuration, stream + "|absolute"),
                _bootstrap(percentages, configuration, stream + "|relative_nonzero_subset"), tuple(warnings)))
    return AnalysisReport(plan, runs, configuration, report, tuple(aggregates), tuple(paired))
