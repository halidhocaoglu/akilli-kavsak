from dataclasses import replace
import math

import pytest

from rl_engine.analysis import (AnalysisError, Controller, MeasurementWindow, ResultSchema,
                                RunKey, RunStatus, candidate_metrics, check_completeness,
                                generate_matrix, to_data)


def test_nine_scenario_81_run_matrix(plan_factory, make_run):
    plan = plan_factory(scenarios=tuple(f"synthetic_case_{i}" for i in range(9)))
    matrix = generate_matrix(plan)
    assert len(matrix) == len(set(matrix)) == 81
    runs = tuple(make_run(plan, key) for key in matrix)
    report = check_completeness(plan, runs)
    assert report.complete and report.expected_count == report.eligible_completed_count == 81


def test_arbitrary_plan_dimensions_and_controller_subset(plan_factory):
    plan = plan_factory(scenarios=("north, evening", "ünicode demand", "case-3", "case-4"),
                        controllers=(Controller.FIXED_TIME, Controller.RULE_BASED), seeds=(1, 3))
    assert len(generate_matrix(plan)) == 16
    assert generate_matrix(plan) == generate_matrix(replace(plan, scenarios=tuple(reversed(plan.scenarios))))


@pytest.mark.parametrize("changes", [
    {"run_id": ""}, {"experiment_id": " "}, {"seed": True}, {"seed": -1},
    {"controller": "dqn"}, {"status": "completed"}, {"context": "mock_test"},
    {"schema_version": "future"}, {"is_synthetic": 1}, {"model_id": None},
    {"reason": "failed"}, {"provenance": {"bad": float("nan")}}, {"provenance": {"bad": object()}},
])
def test_run_schema_rejects_malformed(plan, make_run, changes):
    with pytest.raises(AnalysisError):
        make_run(plan, **changes)


@pytest.mark.parametrize("status", [RunStatus.FAILED, RunStatus.INCOMPLETE, RunStatus.EXCLUDED])
def test_unsuccessful_runs_require_reasons(plan, make_run, status):
    with pytest.raises(AnalysisError, match="reason"):
        make_run(plan, status=status)
    run = make_run(plan, status=status, reason="synthetic controlled failure", metrics={})
    report = check_completeness(plan, (run,))
    assert report.eligible_completed_count == 0
    assert any(issue.code == status.value.upper() + "_RUN" and issue.detail == run.reason for issue in report.issues)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, True, "0", 10**1000])
def test_invalid_metric_values_rejected(plan, make_run, value):
    with pytest.raises(AnalysisError):
        plan.schema.normalize(make_run(plan, metrics={"avg_waiting_time_s": value}))


def test_missing_is_not_zero_and_counts_are_integers(plan, make_run):
    zero = plan.schema.normalize(make_run(plan, metrics={"avg_waiting_time_s": 0.0, "throughput": 0}))
    assert zero.metrics["avg_waiting_time_s"] == 0 and zero.metrics["throughput"] == 0
    assert zero.metrics["p95_waiting_time_s"] is None
    with pytest.raises(AnalysisError, match="integer count"):
        plan.schema.normalize(make_run(plan, metrics={"throughput": 1.5}))
    with pytest.raises(AnalysisError, match="Unknown metrics"):
        plan.schema.normalize(make_run(plan, metrics={"not_declared": 1}))


@pytest.mark.parametrize("window", [(0, 0), (-1, 10), (0, -1), (math.inf, 10), (True, 10)])
def test_invalid_windows(window):
    with pytest.raises(AnalysisError):
        MeasurementWindow(*window)


def test_all_candidate_metric_definitions_are_configurable():
    metrics = candidate_metrics()
    assert len(metrics) == 10 and len({item.name for item in metrics}) == 10
    assert next(item for item in metrics if item.name == "p95_waiting_time_s").is_run_percentile
    with pytest.raises(AnalysisError):
        ResultSchema((metrics[0], metrics[0]))
    with pytest.raises(AnalysisError):
        replace(metrics[0], maximum=-1)


@pytest.mark.parametrize("context,seeds", [("training", (1,)), ("validation", (2,)), ("evaluation", (100,)),
                                          ("training", (200,)), ("validation", (100,))])
def test_seed_separation(plan_factory, context, seeds):
    with pytest.raises(AnalysisError):
        plan_factory(context=context, seeds=seeds)


def test_configurable_seed_sets_preserve_reserved_separation(plan_factory, plan):
    protocol = replace(plan.protocol, reserved_evaluation_seeds=(1, 2, 3, 44))
    expanded = plan_factory(protocol=protocol, seeds=(44,))
    assert {key.seed for key in generate_matrix(expanded)} == {44}
    assert len(generate_matrix(plan_factory(context="training", seeds=(100, 101)))) == 6
    assert len(generate_matrix(plan_factory(context="validation", seeds=(200,)))) == 3


def test_duplicate_key_rejects_all_copies(plan, runs):
    copy = replace(runs[0], run_id="second-identifier")
    report = check_completeness(plan, runs + (copy,))
    assert report.eligible_completed_count == len(runs) - 1
    assert runs[0].run_id not in report.eligible_run_ids and copy.run_id not in report.eligible_run_ids
    assert any(issue.code == "DUPLICATE_KEY" for issue in report.issues)


def test_duplicate_id_across_keys_rejects_both(plan, runs):
    changed = (runs[0], replace(runs[1], run_id=runs[0].run_id), *runs[2:])
    report = check_completeness(plan, changed)
    assert report.eligible_completed_count == len(runs) - 2
    assert any(issue.code == "DUPLICATE_RUN_ID" for issue in report.issues)


def test_missing_failed_incomplete_excluded_and_counterparts(plan, runs):
    altered = (replace(runs[1], status=RunStatus.FAILED, reason="synthetic load error"),
               replace(runs[2], status=RunStatus.INCOMPLETE, reason="synthetic timeout"),
               replace(runs[3], status=RunStatus.EXCLUDED, reason="predeclared synthetic exclusion"), *runs[4:])
    report = check_completeness(plan, altered)
    codes = {issue.code for issue in report.issues}
    assert {"MISSING_RUN", "FAILED_RUN", "INCOMPLETE_RUN", "EXCLUDED_RUN", "MISSING_COUNTERPART"} <= codes
    assert report.missing_keys == (runs[0].key,) and not report.complete
    assert report.eligible_completed_count == len(runs) - 4


@pytest.mark.parametrize("changes,code", [
    ({"seed": 100}, "UNEXPECTED_RUN"), ({"scenario": "not planned"}, "UNEXPECTED_RUN"),
    ({"window": MeasurementWindow(300, 3599)}, "WINDOW_MISMATCH"),
    ({"window": MeasurementWindow(299, 3600)}, "WINDOW_MISMATCH"),
    ({"comparison_config": {"other": "version"}}, "CONFIGURATION_MISMATCH"),
    ({"scenario_config": {"route_version": "other"}}, "CONFIGURATION_MISMATCH"),
    ({"controller_config": {"policy_version": "other"}}, "CONFIGURATION_MISMATCH"),
    ({"experiment_id": "other"}, "EXPERIMENT_MISMATCH"), ({"context": "training"}, "EXPERIMENT_MISMATCH"),
    ({"is_synthetic": False}, "EXPERIMENT_MISMATCH"), ({"model_id": "other"}, "MODEL_MISMATCH"),
])
def test_incompatible_runs_are_reported(plan, runs, changes, code):
    report = check_completeness(plan, (replace(runs[0], **changes), *runs[1:]))
    assert any(issue.code == code for issue in report.issues)
    assert runs[0].run_id not in report.eligible_run_ids


def test_unbound_model_plan_still_rejects_mixed_dqn_models(plan, runs):
    plan = replace(plan, dqn_model_id=None)
    changed = tuple(replace(item, model_id="other") if item.controller is Controller.DQN and item.seed == 2 else item for item in runs)
    report = check_completeness(plan, changed)
    assert sum(issue.code == "MODEL_SET_MISMATCH" for issue in report.issues) == 3


def test_missing_metric_is_explicit_but_other_metrics_remain_eligible(plan, runs):
    report = check_completeness(plan, (replace(runs[0], metrics={"throughput": 0}), *runs[1:]))
    assert report.eligible_completed_count == len(runs)
    assert sum(issue.code == "MISSING_METRIC" for issue in report.issues) == 2
    assert not report.complete


def test_nested_metadata_snapshots_are_immutable(plan, make_run):
    source = {"nested": [1, {"key": "original"}]}
    run = make_run(plan, provenance=source)
    source["nested"][1]["key"] = "changed"
    assert run.provenance["nested"][1]["key"] == "original"
    with pytest.raises(TypeError):
        run.provenance["nested"][1]["key"] = "changed"
    data = to_data(run)
    data["provenance"]["nested"][1]["key"] = "also changed"
    assert run.provenance["nested"][1]["key"] == "original"
