"""Explicit CSV mappings and exclusive JSON/CSV analysis bundles."""

from collections.abc import Mapping
import csv
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import platform
import tempfile
from types import MappingProxyType

from ..config import ExperimentProtocol
from ..output_paths import create_output_directory
from .contracts import (ANALYSIS_VERSION, AnalysisError, Controller, Direction,
                        ExperimentPlan, MeasurementWindow, MetricSpec, ResultSchema,
                        RunResult, RunStatus, freeze_json, to_data)
from .statistics import AnalysisReport

DATASET_VERSION = "ai-experiment-dataset-v1"
MAX_INPUT_BYTES = 64 * 1024 * 1024
JSON_FIELDS = ("comparison_config", "scenario_config", "controller_config", "provenance")
SCALAR_FIELDS = ("schema_version", "experiment_id", "run_id", "controller", "scenario", "seed", "context",
                 "warmup_duration_s", "measurement_duration_s", "status", "is_synthetic", "model_id", "reason")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AnalysisError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def _loads(value):
    def invalid_constant(value):
        raise AnalysisError("Non-finite JSON constant: " + value)
    return json.loads(value, object_pairs_hook=_object, parse_constant=invalid_constant)


def _dumps(value):
    return json.dumps(to_data(value), ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _guard_input(path):
    path = Path(path)
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise AnalysisError("Result import exceeds 64 MiB input limit")
    return path


def _run_from_data(value, schema):
    data = dict(value)
    data["controller"] = Controller(data["controller"])
    data["status"] = RunStatus(data["status"])
    data["window"] = MeasurementWindow(**data["window"])
    return schema.normalize(RunResult(**data))


def _plan_from_data(value):
    data = dict(value)
    schema = dict(data["schema"])
    metrics = []
    for source in schema["metrics"]:
        item = dict(source)
        item["direction"] = Direction(item["direction"])
        metrics.append(MetricSpec(**item))
    schema["metrics"] = tuple(metrics)
    data["schema"] = ResultSchema(**schema)
    data["protocol"] = ExperimentProtocol(**data["protocol"])
    data["window"] = MeasurementWindow(**data["window"])
    data["controllers"] = tuple(Controller(item) for item in data["controllers"])
    data["scenarios"], data["seeds"] = tuple(data["scenarios"]), tuple(data["seeds"])
    return ExperimentPlan(**data)


def load_results_json(path) -> tuple[ExperimentPlan, tuple[RunResult, ...]]:
    try:
        value = _loads(_guard_input(path).read_text(encoding="utf-8"))
        if not isinstance(value, dict) or set(value) != {"dataset_version", "plan", "runs"} or value["dataset_version"] != DATASET_VERSION or not isinstance(value["runs"], list):
            raise AnalysisError("Unsupported result dataset")
        plan = _plan_from_data(value["plan"])
        return plan, tuple(_run_from_data(item, plan.schema) for item in value["runs"])
    except AnalysisError:
        raise
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise AnalysisError(f"Cannot import result JSON: {exc}") from exc


@dataclass(frozen=True)
class CSVMapping:
    """Internal target -> external column; constants are explicitly supplied data.

    Missing run identifiers or provenance are not fabricated. A draft simulation
    CSV needs explicit enrichment if it lacks required experimental context.
    """

    fields: Mapping
    metric_columns: Mapping
    constants: Mapping
    controller_aliases: Mapping
    missing_values: tuple[str, ...] = ("",)

    def __post_init__(self):
        for name in ("fields", "metric_columns", "constants", "controller_aliases"):
            if not isinstance(getattr(self, name), Mapping):
                raise AnalysisError(f"CSV {name} must be a mapping")
        allowed = set(SCALAR_FIELDS + JSON_FIELDS)
        if set(self.fields) - allowed or set(self.constants) - allowed or set(self.fields) & set(self.constants):
            raise AnalysisError("Unknown or ambiguous CSV target fields")
        required = allowed - {"model_id", "reason"}
        if required - (set(self.fields) | set(self.constants)):
            raise AnalysisError("CSV mapping must explicitly provide all required run context")
        columns = tuple(self.fields.values()) + tuple(self.metric_columns.values())
        if any(not isinstance(item, str) or not item for item in columns) or len(set(columns)) != len(columns):
            raise AnalysisError("CSV source columns must be distinct non-empty strings")
        if not isinstance(self.missing_values, tuple) or any(not isinstance(item, str) for item in self.missing_values):
            raise AnalysisError("Missing CSV tokens must be explicit strings")
        if any(not isinstance(key, str) or not key.strip() or not isinstance(value, Controller) for key, value in self.controller_aliases.items()):
            raise AnalysisError("Controller aliases must map strings to typed controllers")
        for name in ("fields", "metric_columns", "constants"):
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
        object.__setattr__(self, "controller_aliases", MappingProxyType(dict(self.controller_aliases)))


def internal_csv_mapping(schema):
    return CSVMapping({name: name for name in SCALAR_FIELDS + JSON_FIELDS},
                      {item.name: "metric:" + item.name for item in schema.metrics}, {}, {})


def load_results_csv(path, schema: ResultSchema, mapping: CSVMapping) -> tuple[RunResult, ...]:
    try:
        if not isinstance(schema, ResultSchema) or not isinstance(mapping, CSVMapping):
            raise AnalysisError("CSV import requires typed schema and mapping")
        definitions = {item.name: item for item in schema.metrics}
        if set(mapping.metric_columns) - set(definitions):
            raise AnalysisError("CSV mapping contains unknown metrics")
        results = []
        with _guard_input(path).open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            header = reader.fieldnames
            if not header or len(set(header)) != len(header) or any(not item for item in header):
                raise AnalysisError("CSV header must be present and unique")
            if (set(mapping.fields.values()) | set(mapping.metric_columns.values())) - set(header):
                raise AnalysisError("CSV is missing mapped columns")
            for line, row in enumerate(reader, 2):
                try:
                    if None in row or any(value is None for value in row.values()):
                        raise AnalysisError("CSV row width differs from header")
                    data = to_data(mapping.constants)
                    for name, column in mapping.fields.items():
                        data[name] = _loads(row[column]) if name in JSON_FIELDS else row[column]
                    data.setdefault("model_id", None); data.setdefault("reason", None)
                    for name in ("model_id", "reason"):
                        if data[name] == "":
                            data[name] = None
                    controller = data["controller"]
                    data["controller"] = mapping.controller_aliases.get(controller, controller)
                    seed = data["seed"]
                    data["seed"] = int(seed) if isinstance(seed, str) else seed
                    label = data["is_synthetic"]
                    if isinstance(label, str):
                        if label not in ("true", "false"):
                            raise AnalysisError("is_synthetic must be true or false")
                        data["is_synthetic"] = label == "true"
                    warmup, duration = data.pop("warmup_duration_s"), data.pop("measurement_duration_s")
                    data["window"] = {"warmup_duration_s": float(warmup) if isinstance(warmup, str) else warmup,
                                      "measurement_duration_s": float(duration) if isinstance(duration, str) else duration}
                    metrics = {}
                    for name, spec in definitions.items():
                        raw = row[mapping.metric_columns[name]] if name in mapping.metric_columns else ""
                        if name not in mapping.metric_columns or raw in mapping.missing_values:
                            metrics[name] = None
                        else:
                            metrics[name] = int(raw) if spec.kind == "count" else float(raw)
                    data["metrics"] = metrics
                    results.append(_run_from_data(data, schema))
                except (AnalysisError, ValueError, TypeError, KeyError, OverflowError) as exc:
                    raise AnalysisError(f"Invalid CSV row {line}: {exc}") from exc
        return tuple(results)
    except AnalysisError:
        raise
    except (OSError, ValueError, TypeError, csv.Error, OverflowError) as exc:
        raise AnalysisError(f"Cannot import result CSV: {exc}") from exc


def _csv(headers, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _run_csv(plan, runs):
    headers = SCALAR_FIELDS + JSON_FIELDS + tuple("metric:" + item.name for item in plan.schema.metrics)
    rows = []
    for run in runs:
        data = to_data(run)
        data.update(data.pop("window"))
        metrics = data.pop("metrics")
        data["is_synthetic"] = "true" if data["is_synthetic"] else "false"
        for name in JSON_FIELDS:
            data[name] = _dumps(data[name])
        data.update({"metric:" + item.name: metrics[item.name] for item in plan.schema.metrics})
        rows.append(data)
    return _csv(headers, rows)


def _publish(directory, name, data):
    if Path(name).name != name or "\\" in name or Path(name).suffix not in (".csv", ".json"):
        raise AnalysisError("Output requires a plain JSON/CSV filename")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, prefix=".analysis-", delete=False) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        # Never overwrite an existing file, including a raw result or symlink.
        os.link(temporary, directory / name)
    except OSError as exc:
        raise AnalysisError(f"Cannot publish analysis output {name}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export_analysis(report: AnalysisReport, directory) -> Path:
    if not isinstance(report, AnalysisReport):
        raise AnalysisError("Typed AnalysisReport required")
    dataset = {"dataset_version": DATASET_VERSION, "plan": to_data(report.plan), "runs": to_data(report.runs)}
    completeness = {**to_data(report.completeness), "complete": report.completeness.complete}
    analysis = {"analysis_version": ANALYSIS_VERSION, "python_version": platform.python_version(),
                **to_data(report), "completeness": completeness}
    stats = []
    for row in report.aggregates:
        stats.append({"group_by": _dumps(row.group_by), "group_key": _dumps(row.group_key), "metric": row.metric,
                      "unit": row.unit, "expected_runs": row.expected_runs, "eligible_runs": row.eligible_runs,
                      "unavailable_runs": row.unavailable_runs, **{key: value for key, value in to_data(row.statistics).items() if key != "quantiles"},
                      "quantiles_json": _dumps(row.statistics.quantiles), "warnings_json": _dumps(row.warnings)})
    stat_headers = ("group_by", "group_key", "metric", "unit", "expected_runs", "eligible_runs", "unavailable_runs",
                    "sample_count", "missing_count", "total_count", "mean", "median", "sample_standard_deviation",
                    "minimum", "maximum", "quantiles_json", "warnings_json")
    pairs = []
    for row in report.comparisons:
        pairs.append({"scenario": row.scenario, "candidate": row.specification.candidate.value,
                      "baseline": row.specification.baseline.value, "metric": row.specification.metric,
                      "unit": row.unit, "direction": row.direction.value, "matched_count": row.matched_count,
                      "relative_sample_count": row.relative_sample_count, "mean_absolute_difference": row.mean_absolute_difference,
                      "mean_relative_improvement_percent": row.mean_relative_improvement_percent,
                      "absolute_ci_json": _dumps(row.absolute_confidence_interval),
                      "relative_ci_json": _dumps(row.relative_confidence_interval), "pairs_json": _dumps(row.pairs),
                      "missing_pairs_json": _dumps(row.missing_pairs), "zero_denominator_seeds_json": _dumps(row.zero_denominator_seeds),
                      "warnings_json": _dumps(row.warnings)})
    pair_headers = ("scenario", "candidate", "baseline", "metric", "unit", "direction", "matched_count", "relative_sample_count",
                    "mean_absolute_difference", "mean_relative_improvement_percent", "absolute_ci_json", "relative_ci_json",
                    "pairs_json", "missing_pairs_json", "zero_denominator_seeds_json", "warnings_json")
    # Serialize everything before creating the output directory. analysis.json is
    # published last; an interrupted bundle never has a misleading completion file.
    outputs = {"results.json": _dumps(dataset) + "\n", "results.csv": _run_csv(report.plan, report.runs),
               "statistics.csv": _csv(stat_headers, stats), "comparisons.csv": _csv(pair_headers, pairs),
               "completeness.json": _dumps(completeness) + "\n", "analysis.json": _dumps(analysis) + "\n"}
    directory = create_output_directory(directory, AnalysisError)
    for name, data in outputs.items():
        _publish(directory, name, data)
    return directory
