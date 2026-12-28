"""Audit all runs before aggregation; duplicates are never resolved by order."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .contracts import Controller, ExperimentPlan, RunKey, RunResult, RunStatus, generate_matrix


@dataclass(frozen=True)
class IntegrityIssue:
    code: str
    key: RunKey
    run_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class CompletenessReport:
    expected_count: int
    received_count: int
    eligible_completed_count: int
    missing_keys: tuple[RunKey, ...]
    eligible_run_ids: tuple[str, ...]
    issues: tuple[IntegrityIssue, ...]

    @property
    def complete(self) -> bool:
        return not self.issues


def check_completeness(plan: ExperimentPlan, results) -> CompletenessReport:
    runs = tuple(plan.schema.normalize(item) for item in results)
    expected = set(generate_matrix(plan))
    by_key = defaultdict(list)
    id_counts = Counter(item.run_id for item in runs)
    for run in runs:
        by_key[run.key].append(run)
    issues, blocked = [], set()

    def issue(code, key, ids, detail, *, block=True):
        ids = tuple(sorted(ids))
        issues.append(IntegrityIssue(code, key, ids, detail))
        if block:
            blocked.update(ids)

    missing = tuple(sorted(expected - set(by_key)))
    for key in missing:
        issue("MISSING_RUN", key, (), "Expected run is absent")
    for key, group in sorted(by_key.items()):
        ids = tuple(item.run_id for item in group)
        if len(group) > 1:
            issue("DUPLICATE_KEY", key, ids, "All runs for this key are ineligible; no first/last selection")
        for run in sorted(group, key=lambda item: item.run_id):
            if id_counts[run.run_id] > 1:
                issue("DUPLICATE_RUN_ID", key, (run.run_id,), "Run identifier is not unique")
            if key not in expected:
                issue("UNEXPECTED_RUN", key, (run.run_id,), "Scenario, seed or controller is outside plan")
            if run.experiment_id != plan.experiment_id or run.context != plan.context or run.is_synthetic != plan.is_synthetic:
                issue("EXPERIMENT_MISMATCH", key, (run.run_id,), "Experiment/context/synthetic label differs")
            if run.window != plan.window:
                issue("WINDOW_MISMATCH", key, (run.run_id,), "Warm-up or measurement duration differs")
            if (run.comparison_config != plan.comparison_config
                    or run.scenario_config != plan.scenario_configurations.get(run.scenario)
                    or run.controller_config != plan.controller_configurations.get(run.controller.value)):
                issue("CONFIGURATION_MISMATCH", key, (run.run_id,), "Comparison/scenario/controller configuration differs")
            if run.controller is Controller.DQN and plan.dqn_model_id is not None and run.model_id != plan.dqn_model_id:
                issue("MODEL_MISMATCH", key, (run.run_id,), "DQN model is not the frozen planned model")
            if run.status is not RunStatus.COMPLETED:
                issue(run.status.value.upper() + "_RUN", key, (run.run_id,), run.reason)
            else:
                for name, value in run.metrics.items():
                    if value is None:
                        issue("MISSING_METRIC", key, (run.run_id,), name, block=False)

    if plan.dqn_model_id is None:
        candidates = [item for item in runs if item.controller is Controller.DQN
                      and item.run_id not in blocked and item.status is RunStatus.COMPLETED]
        if len({item.model_id for item in candidates}) > 1:
            for item in candidates:
                issue("MODEL_SET_MISMATCH", item.key, (item.run_id,), "Multiple DQN models would be mixed under one controller")
    eligible = tuple(sorted(item.run_id for item in runs if item.run_id not in blocked))
    eligible_keys = {item.key for item in runs if item.run_id in eligible}
    if len(plan.controllers) > 1:
        for scenario in sorted(plan.scenarios):
            for seed in sorted(plan.seeds):
                absent = [controller for controller in plan.controllers if RunKey(scenario, seed, controller) not in eligible_keys]
                for controller in sorted(absent, key=lambda item: item.value):
                    issue("MISSING_COUNTERPART", RunKey(scenario, seed, controller), (), "No eligible completed controller counterpart")
    ordered = tuple(sorted(issues, key=lambda item: (item.code, item.key, item.run_ids, item.detail)))
    return CompletenessReport(len(expected), len(runs), len(eligible), missing, eligible, ordered)


def eligible_runs(plan, results, report):
    ids = set(report.eligible_run_ids)
    return {item.key: item for item in (plan.schema.normalize(run) for run in results) if item.run_id in ids}
