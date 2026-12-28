from dataclasses import replace
import math
import random

import numpy as np
import pytest

from rl_engine.analysis import (AnalysisConfig, AnalysisError, ComparisonSpec, Controller,
                                RunStatus, analyze, describe, to_data)


def test_hand_calculated_descriptives_and_type7_quantiles():
    result = describe([1, 2, 3, 4, None], (0, .25, .5, .75, 1))
    assert (result.sample_count, result.missing_count, result.total_count) == (4, 1, 5)
    assert result.mean == result.median == 2.5
    assert result.sample_standard_deviation == pytest.approx(math.sqrt(5 / 3))
    assert result.minimum == 1 and result.maximum == 4
    assert [item.value for item in result.quantiles] == [1, 1.75, 2.5, 3.25, 4]


@pytest.mark.parametrize("values", [[], [None], [None, None]])
def test_empty_statistics_are_unavailable(values):
    result = describe(values)
    assert result.sample_count == 0 and result.missing_count == len(values)
    assert all(value is None for value in (result.mean, result.median, result.sample_standard_deviation, result.minimum, result.maximum))
    assert all(item.value is None for item in result.quantiles)


def test_single_value_has_no_sample_standard_deviation():
    result = describe([0, None])
    assert result.sample_count == 1 and result.mean == result.median == result.minimum == result.maximum == 0
    assert result.sample_standard_deviation is None


@pytest.mark.parametrize("values", [[True], ["3"], [float("nan")], [float("inf")]])
def test_descriptive_rejects_invalid_values(values):
    with pytest.raises(AnalysisError):
        describe(values)


@pytest.mark.parametrize("changes", [{"quantiles": (.5, .5)}, {"quantiles": (-.1,)}, {"quantiles": (float("nan"),)},
                                     {"analysis_seed": True}, {"confidence_level": 1}, {"bootstrap_samples": 99},
                                     {"small_sample_threshold": 3}, {"group_by": ("unknown",)}, {"scenario_pooling": "auto"}])
def test_invalid_analysis_configuration(changes):
    with pytest.raises(AnalysisError):
        AnalysisConfig(**{"analysis_seed": 17, **changes})


def test_large_finite_values_do_not_create_infinite_summary():
    result = describe([1e308, 1e308])
    assert result.mean == result.median == 1e308 and result.sample_standard_deviation == 0


def test_grouping_uses_planned_counts_and_reports_unavailable_runs(plan, runs):
    altered = (replace(runs[0], status=RunStatus.FAILED, reason="synthetic failure"), *runs[1:])
    report = analyze(plan, altered, AnalysisConfig(17, bootstrap_samples=100))
    group = next(item for item in report.aggregates if item.group_key == ("dqn", "synthetic_A") and item.metric == "avg_waiting_time_s")
    assert group.expected_runs == 3 and group.eligible_runs == 2 and group.unavailable_runs == 1
    assert group.statistics.sample_count == 2 and group.statistics.missing_count == 1
    percentile = next(item for item in report.aggregates if item.metric == "p95_waiting_time_s")
    assert any("NOT_A_POOLED" in warning for warning in percentile.warnings)


def test_grouping_by_seed_is_supported(plan, runs):
    report = analyze(plan, runs, AnalysisConfig(17, group_by=("controller", "scenario", "seed")))
    assert len(report.aggregates) == len(runs) * len(plan.schema.metrics)
    assert all(item.statistics.sample_count == 1 and item.statistics.sample_standard_deviation is None for item in report.aggregates)


def test_heterogeneous_scenario_pooling_requires_explicit_strategy(plan_factory, make_run):
    from rl_engine.analysis import generate_matrix
    plan = plan_factory(scenarios=("synthetic_A", "synthetic_B"))
    runs = tuple(make_run(plan, key) for key in generate_matrix(plan))
    config = AnalysisConfig(17, group_by=("controller",))
    with pytest.raises(AnalysisError, match="pooling"):
        analyze(plan, runs, config)
    report = analyze(plan, runs, replace(config, scenario_pooling="equal_run"))
    assert all(item.statistics.sample_count == 6 for item in report.aggregates)
    assert all(any("EQUAL_RUN" in warning for warning in item.warnings) for item in report.aggregates)


def test_matched_differences_improvement_and_zero_baseline(plan, runs):
    changed = []
    for run in runs:
        waiting = ((8, 12, 0) if run.controller is Controller.DQN else (10, 10, 0))[run.seed - 1]
        changed.append(replace(run, metrics={**run.metrics, "avg_waiting_time_s": waiting}))
    spec = ComparisonSpec(Controller.DQN, Controller.FIXED_TIME, "avg_waiting_time_s")
    row = analyze(plan, changed, AnalysisConfig(17, bootstrap_samples=100), (spec,)).comparisons[0]
    assert row.matched_count == 3 and row.relative_sample_count == 2
    assert [item.absolute_difference for item in row.pairs] == [-2, 2, 0]
    assert [item.relative_improvement_percent for item in row.pairs] == [20, -20, None]
    assert row.mean_absolute_difference == row.mean_relative_improvement_percent == 0
    assert row.zero_denominator_seeds == (3,)
    assert any("SMALL_PAIRED_SAMPLE:n=3" == warning for warning in row.warnings)
    assert row.absolute_confidence_interval.method == "paired_percentile_bootstrap_of_mean"


@pytest.mark.parametrize("baseline", [Controller.FIXED_TIME, Controller.RULE_BASED])
@pytest.mark.parametrize("metric,expected", [("avg_waiting_time_s", -100.0), ("throughput", 100.0)])
def test_metric_direction_and_configurable_comparisons(plan, runs, baseline, metric, expected):
    changed = tuple(replace(run, metrics={**run.metrics, metric: 20 if run.controller is Controller.DQN else 10}) for run in runs)
    spec = ComparisonSpec(Controller.DQN, baseline, metric)
    row = analyze(plan, changed, AnalysisConfig(17, bootstrap_samples=100), (spec,)).comparisons[0]
    assert row.mean_relative_improvement_percent == expected
    assert row.mean_absolute_difference == 10
    assert row.absolute_confidence_interval.lower == row.absolute_confidence_interval.upper == 10


def test_missing_and_incompatible_pairs_are_never_used(plan, runs):
    changed = tuple(replace(run, window=replace(run.window, measurement_duration_s=3500))
                    if run.controller is Controller.FIXED_TIME and run.seed == 1
                    else replace(run, metrics={**run.metrics, "avg_waiting_time_s": None})
                    if run.controller is Controller.DQN and run.seed == 2 else run
                    for run in runs if not (run.controller is Controller.FIXED_TIME and run.seed == 3))
    row = analyze(plan, changed, AnalysisConfig(17, bootstrap_samples=100),
                  (ComparisonSpec(Controller.DQN, Controller.FIXED_TIME, "avg_waiting_time_s"),)).comparisons[0]
    assert row.matched_count == 0 and len(row.missing_pairs) == 3
    assert row.mean_absolute_difference is None and row.absolute_confidence_interval is None
    assert any("WINDOW_MISMATCH" in reason for reason in row.missing_pairs[0].baseline_reasons)
    assert row.missing_pairs[1].candidate_reasons == ("MISSING_METRIC:avg_waiting_time_s",)
    assert any("MISSING_RUN" in reason for reason in row.missing_pairs[2].baseline_reasons)


def test_one_pair_has_no_confidence_interval(plan, runs):
    row = analyze(plan, [item for item in runs if item.seed == 1], AnalysisConfig(17, bootstrap_samples=100),
                  (ComparisonSpec(Controller.DQN, Controller.FIXED_TIME, "throughput"),)).comparisons[0]
    assert row.matched_count == 1 and row.absolute_confidence_interval is None


def test_bootstrap_reproducible_and_independent_of_global_rng(plan, runs):
    runs = tuple(replace(item, metrics={**item.metrics, "avg_waiting_time_s": item.seed * item.seed})
                 if item.controller is Controller.DQN else item for item in runs)
    config = AnalysisConfig(712, bootstrap_samples=200)
    spec = (ComparisonSpec(Controller.DQN, Controller.FIXED_TIME, "avg_waiting_time_s"),)
    random_before, numpy_before = random.getstate(), np.random.get_state()
    first = analyze(plan, runs, config, spec)
    second = analyze(plan, reversed(runs), config, spec)
    assert to_data(first) == to_data(second)
    assert random.getstate() == random_before
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0] and numpy_before[2:] == numpy_after[2:]
    np.testing.assert_array_equal(numpy_before[1], numpy_after[1])


def test_duplicate_result_order_does_not_change_analysis(plan, runs):
    duplicates = (*runs, replace(runs[0], metrics={**runs[0].metrics, "throughput": 99}))
    config = AnalysisConfig(17, bootstrap_samples=100)
    assert to_data(analyze(plan, duplicates, config)) == to_data(analyze(plan, reversed(duplicates), config))


def test_no_pairing_across_scenarios(plan_factory, make_run):
    from rl_engine.analysis import generate_matrix
    plan = plan_factory(scenarios=("synthetic_A", "synthetic_B"))
    runs = tuple(make_run(plan, key) for key in generate_matrix(plan)
                 if not (key.scenario == "synthetic_A" and key.controller is Controller.FIXED_TIME)
                 and not (key.scenario == "synthetic_B" and key.controller is Controller.DQN))
    rows = analyze(plan, runs, AnalysisConfig(17, bootstrap_samples=100),
                   (ComparisonSpec(Controller.DQN, Controller.FIXED_TIME, "throughput"),)).comparisons
    assert len(rows) == 2 and all(row.matched_count == 0 for row in rows)
