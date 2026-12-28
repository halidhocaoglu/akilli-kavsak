import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from rl_engine.analysis import (AnalysisConfig, AnalysisError, ComparisonSpec, Controller,
                                CSVMapping, RunStatus, analyze, export_analysis, generate_matrix,
                                internal_csv_mapping, load_results_csv, load_results_json, to_data)


def test_import_is_independent_of_training_and_torch():
    script = "import sys; import rl_engine.analysis; assert not any(n.startswith(('rl_engine.training', 'torch', 'traci', 'fastapi')) for n in sys.modules)"
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_bounded_81_run_integration_and_round_trip(tmp_path, plan_factory, make_run):
    plan = plan_factory(scenarios=tuple(f"synthetic_case_{i}" for i in range(9)))
    runs = tuple(make_run(plan, key) for key in generate_matrix(plan))
    specs = (ComparisonSpec(Controller.DQN, Controller.FIXED_TIME, "avg_waiting_time_s"),
             ComparisonSpec(Controller.DQN, Controller.RULE_BASED, "throughput"))
    report = analyze(plan, runs, AnalysisConfig(919, bootstrap_samples=100, provenance={"fixture": "bounded synthetic test"}), specs)
    output = export_analysis(report, tmp_path / "analysis")
    assert report.completeness.complete and report.completeness.expected_count == 81
    assert len(report.comparisons) == 18
    assert {item.name for item in output.iterdir()} == {"results.json", "results.csv", "analysis.json", "completeness.json", "statistics.csv", "comparisons.csv"}
    restored_plan, restored_runs = load_results_json(output / "results.json")
    csv_runs = load_results_csv(output / "results.csv", restored_plan.schema, internal_csv_mapping(restored_plan.schema))
    assert to_data(restored_plan) == to_data(plan)
    assert to_data(restored_runs) == to_data(report.runs) == to_data(csv_runs)
    assert to_data(analyze(restored_plan, csv_runs, report.configuration, specs)) == to_data(report)
    metadata = json.loads((output / "analysis.json").read_text())
    assert metadata["configuration"]["analysis_seed"] == 919 and metadata["completeness"]["complete"] is True
    assert metadata["plan"]["is_synthetic"] is True
    with (output / "statistics.csv").open(newline="") as file:
        assert len(list(csv.DictReader(file))) == len(report.aggregates)
    with (output / "comparisons.csv").open(newline="") as file:
        assert len(list(csv.DictReader(file))) == len(report.comparisons)


def test_failed_excluded_incomplete_and_missing_metrics_survive_io(tmp_path, plan, runs):
    altered = (replace(runs[0], status=RunStatus.FAILED, reason="synthetic model failure", metrics={}),
               replace(runs[1], status=RunStatus.INCOMPLETE, reason="synthetic timeout"),
               replace(runs[2], status=RunStatus.EXCLUDED, reason="predeclared synthetic reason"),
               replace(runs[3], metrics={"avg_waiting_time_s": 0.0, "throughput": 0}), *runs[4:])
    report = analyze(plan, altered, AnalysisConfig(17, bootstrap_samples=100))
    output = export_analysis(report, tmp_path / "analysis")
    _, restored = load_results_json(output / "results.json")
    csv_runs = load_results_csv(output / "results.csv", plan.schema, internal_csv_mapping(plan.schema))
    assert to_data(restored) == to_data(report.runs) == to_data(csv_runs)
    assert restored[0].reason == "synthetic model failure"
    assert restored[3].metrics["avg_waiting_time_s"] == 0 and restored[3].metrics["p95_waiting_time_s"] is None
    completeness = json.loads((output / "completeness.json").read_text())
    assert not completeness["complete"] and any(item["code"] == "FAILED_RUN" for item in completeness["issues"])


def test_deterministic_bytes_and_no_raw_overwrite(tmp_path, plan, runs):
    report = analyze(plan, runs, AnalysisConfig(17, bootstrap_samples=100))
    first, second = (export_analysis(report, tmp_path / name) for name in ("first", "second"))
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {path.name: path.read_bytes() for path in second.iterdir()}
    before = {path.name: path.read_bytes() for path in first.iterdir()}
    with pytest.raises(AnalysisError, match="exclusive"):
        export_analysis(report, first)
    assert before == {path.name: path.read_bytes() for path in first.iterdir()}


def test_external_csv_requires_explicit_context_and_field_mapping(tmp_path, plan):
    mapping = CSVMapping(
        fields={"run_id": "identifier", "controller": "policy", "scenario": "case", "seed": "rng", "status": "state"},
        metric_columns={"avg_waiting_time_s": "delay", "throughput": "flow"},
        constants={"schema_version": plan.schema.version, "experiment_id": plan.experiment_id,
                   "context": plan.context, "warmup_duration_s": 300, "measurement_duration_s": 3600,
                   "is_synthetic": True, "comparison_config": to_data(plan.comparison_config),
                   "scenario_config": to_data(plan.scenario_configurations[plan.scenarios[0]]),
                   "controller_config": to_data(plan.controller_configurations["fixed_time"]),
                   "provenance": {"source": "synthetic CSV unit fixture"}},
        controller_aliases={"FT": Controller.FIXED_TIME}, missing_values=("", "NA"))
    mapping = replace(mapping, missing_values=("", "NA"))
    path = tmp_path / "external.csv"
    path.write_text("identifier,policy,case,rng,state,delay,flow\nrow-1,FT,synthetic_A,1,completed,NA,0\n")
    runs = load_results_csv(path, plan.schema, mapping)
    assert runs[0].metrics["avg_waiting_time_s"] is None and runs[0].metrics["throughput"] == 0
    assert runs[0].controller is Controller.FIXED_TIME
    with pytest.raises(AnalysisError, match="required run context"):
        CSVMapping({"controller": "policy"}, {}, {}, {})


@pytest.mark.parametrize("body", ['{"dataset_version":"future"}', '{"x":1,"x":2}', '{"value":NaN}', 'not JSON'])
def test_malformed_json_rejected(tmp_path, body):
    path = tmp_path / "broken.json"
    path.write_text(body)
    with pytest.raises(AnalysisError):
        load_results_json(path)


@pytest.mark.parametrize("damage", ["duplicate_header", "missing_header", "extra_cell", "missing_cell", "nan", "fractional_count", "bool"])
def test_malformed_csv_rejected(tmp_path, plan, runs, damage):
    report = analyze(plan, runs, AnalysisConfig(17, bootstrap_samples=100))
    output = export_analysis(report, tmp_path / "analysis")
    with (output / "results.csv").open(newline="") as file:
        rows = list(csv.reader(file))
    if damage == "duplicate_header":
        rows[0][-1] = rows[0][-2]
    elif damage == "missing_header":
        rows[0][0] = "unknown"
    elif damage == "extra_cell":
        rows[1].append("extra")
    elif damage == "missing_cell":
        rows[1].pop()
    elif damage == "nan":
        rows[1][rows[0].index("metric:avg_waiting_time_s")] = "nan"
    elif damage == "fractional_count":
        rows[1][rows[0].index("metric:throughput")] = "1.5"
    else:
        rows[1][rows[0].index("is_synthetic")] = "1"
    path = tmp_path / "malformed.csv"
    with path.open("w", newline="") as file:
        csv.writer(file).writerows(rows)
    with pytest.raises(AnalysisError):
        load_results_csv(path, plan.schema, internal_csv_mapping(plan.schema))


def test_output_guard_rejects_source_and_git_metadata(tmp_path, plan, runs):
    report = analyze(plan, runs, AnalysisConfig(17, bootstrap_samples=100))
    source = Path(__file__).resolve().parents[2] / "unignored-analysis-output"
    with pytest.raises(AnalysisError, match="ignored"):
        export_analysis(report, source)
    assert not source.exists()
    repository = tmp_path / "repository"
    subprocess.run(["git", "init", str(repository)], capture_output=True, check=True)
    destination = repository / ".git" / "analysis-results"
    with pytest.raises(AnalysisError, match="Git metadata"):
        export_analysis(report, destination)
    assert not destination.exists()
    (repository / ".gitignore").write_text("results/\n")
    output = export_analysis(report, repository / "results" / "analysis")
    assert (output / "analysis.json").exists()


def test_publication_never_overwrites_existing_file(tmp_path, plan, runs, monkeypatch):
    from rl_engine.analysis import io
    original = io._publish
    def concurrent_raw_file(directory, name, data):
        if name == "results.json":
            (directory / name).write_text("raw sentinel")
        return original(directory, name, data)
    monkeypatch.setattr(io, "_publish", concurrent_raw_file)
    report = analyze(plan, runs, AnalysisConfig(17, bootstrap_samples=100))
    destination = tmp_path / "analysis"
    with pytest.raises(AnalysisError):
        export_analysis(report, destination)
    assert (destination / "results.json").read_text() == "raw sentinel"
    assert not (destination / "analysis.json").exists() and not list(destination.glob(".analysis-*"))
