from dataclasses import replace
from pathlib import Path

import pytest

from rl_engine.analysis import (Controller, ExperimentPlan, MeasurementWindow,
                                ResultSchema, RunResult, RunStatus, candidate_metrics,
                                generate_matrix)
from rl_engine.config import load_config


@pytest.fixture
def plan_factory():
    base = load_config(Path(__file__).resolve().parents[2] / "configs/ai_p0.toml")
    protocol = replace(base.experiment_protocol, training_seeds=(100, 101), validation_seeds=(200,))
    def make(scenarios=("synthetic_A",), controllers=tuple(Controller), seeds=(1, 2, 3), **changes):
        metrics = tuple(item for item in candidate_metrics() if item.name in ("avg_waiting_time_s", "p95_waiting_time_s", "throughput"))
        values = dict(experiment_id="synthetic-analysis-test", schema=ResultSchema(metrics),
                      scenarios=scenarios, controllers=controllers, seeds=seeds, protocol=protocol,
                      context="evaluation", window=MeasurementWindow(300, 3600),
                      comparison_config={"measurement_definition": "synthetic-window-v1", "network_version": "synthetic-v1"},
                      scenario_configurations={name: {"route_version": "synthetic:" + name} for name in scenarios},
                      controller_configurations={item.value: {"policy_version": "synthetic:" + item.value} for item in controllers},
                      is_synthetic=True, dqn_model_id="synthetic-fixture-model" if Controller.DQN in controllers else None)
        values.update(changes)
        return ExperimentPlan(**values)
    return make


@pytest.fixture
def plan(plan_factory):
    return plan_factory()


@pytest.fixture
def make_run():
    def make(plan, key=None, **changes):
        key = generate_matrix(plan)[0] if key is None else key
        values = dict(experiment_id=plan.experiment_id, run_id=f"{key.scenario}:{key.seed}:{key.controller.value}",
                      controller=key.controller, scenario=key.scenario, seed=key.seed, context=plan.context,
                      window=plan.window, status=RunStatus.COMPLETED,
                      metrics={"avg_waiting_time_s": 10.0 + key.seed, "p95_waiting_time_s": 20.0 + key.seed, "throughput": 100 + key.seed},
                      comparison_config=plan.comparison_config, scenario_config=plan.scenario_configurations[key.scenario],
                      controller_config=plan.controller_configurations[key.controller.value],
                      provenance={"fixture": "synthetic-unit-test", "code_version": "synthetic-fixture-v1"},
                      is_synthetic=True, model_id="synthetic-fixture-model" if key.controller is Controller.DQN else None, reason=None)
        values.update(changes)
        return RunResult(**values)
    return make


@pytest.fixture
def runs(plan, make_run):
    return tuple(make_run(plan, key) for key in generate_matrix(plan))
