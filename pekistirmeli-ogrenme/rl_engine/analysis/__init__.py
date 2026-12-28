"""Independent run-level experiment analysis; no SUMO or backend imports."""

from .contracts import (ANALYSIS_VERSION, RESULT_VERSION, AnalysisError, Controller, Direction,
                        ExperimentPlan, MeasurementWindow, MetricSpec, ResultSchema, RunKey,
                        RunResult, RunStatus, candidate_metrics, generate_matrix, to_data)
from .integrity import CompletenessReport, IntegrityIssue, check_completeness
from .statistics import (AnalysisConfig, AnalysisReport, ComparisonSpec, ConfidenceInterval,
                         DescriptiveStatistics, GroupStatistics, PairedComparison, analyze, describe)
from .io import CSVMapping, export_analysis, internal_csv_mapping, load_results_csv, load_results_json

__all__ = ["ANALYSIS_VERSION", "RESULT_VERSION", "AnalysisError", "Controller", "Direction", "ExperimentPlan",
           "MeasurementWindow", "MetricSpec", "ResultSchema", "RunKey", "RunResult", "RunStatus", "candidate_metrics",
           "generate_matrix", "to_data", "CompletenessReport", "IntegrityIssue", "check_completeness",
           "AnalysisConfig", "AnalysisReport", "ComparisonSpec", "ConfidenceInterval", "DescriptiveStatistics",
           "GroupStatistics", "PairedComparison", "analyze", "describe", "CSVMapping", "export_analysis",
           "internal_csv_mapping", "load_results_csv", "load_results_json"]
