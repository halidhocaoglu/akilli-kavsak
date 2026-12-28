from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from rl_engine import benchmark as bench
from rl_engine.benchmark import (BenchmarkConfig, BenchmarkError, Deadline, compare_outputs,
                                 load_benchmark_setup, measure, memory_snapshot, run_benchmark,
                                 save_benchmark, synthetic_inputs)
from rl_engine.environment.schema import FeatureSpec, NormalizationSpec, ObservationSchema


@pytest.fixture
def tiny_setup():
    setup = load_benchmark_setup()
    # Test fixture only; the executed benchmark keeps configs/dqn_candidate.toml.
    dqn = replace(setup.training.dqn, hidden_layers=(4,), batch_size=2, minimum_replay_size=2, replay_capacity=8)
    return replace(setup, training=replace(setup.training, dqn=dqn, replay_warmup=2))


@pytest.fixture
def tiny_config():
    return BenchmarkConfig(devices=("cpu",), batch_sizes=(1, 2), warmup=1, repetitions=2,
                           iterations=1, training_warmup=1, training_iterations=1,
                           load_warmup=1, load_iterations=1, max_replay_transitions=8)


@pytest.mark.parametrize("changes", [{"seed": True}, {"seed": -1}, {"devices": ("cuda",)}, {"devices": ("cpu", "cpu")},
                                     {"batch_sizes": (0,)}, {"batch_sizes": (True,)}, {"batch_sizes": (1, 1)},
                                     {"warmup": 0}, {"repetitions": 1}, {"iterations": 101},
                                     {"repetitions": 100, "iterations": 100}, {"max_wall_seconds": 121},
                                     {"max_wall_seconds": float("inf")}, {"rtol": 0}, {"atol": float("nan")},
                                     {"max_replay_transitions": 10001}])
def test_configuration_validation(changes):
    with pytest.raises(BenchmarkError):
        BenchmarkConfig(**changes)


class FakeClock:
    def __init__(self):
        self.value = 0
    def __call__(self):
        self.value += 1000000
        return self.value


def test_timer_synchronization_and_aggregation():
    events = []
    clock = FakeClock()
    row = measure(lambda: events.append("op"), name="fake", device="mps", warmup=2,
                  repetitions=2, iterations=2, deadline=Deadline(110), clock=clock,
                  sync=lambda device: events.append("sync:" + str(device)))
    assert events == ["sync:mps", "op", "sync:mps"] * 6
    assert row["status"] == "completed" and row["completed_samples"] == 4
    assert row["latency_ms"]["mean"] == row["latency_ms"]["median"] == 1
    assert row["latency_ms"]["sample_standard_deviation"] == 0
    assert row["latency_ms"]["quantiles"][0]["value"] == 1
    assert row["repetition_mean_ms"] == [1, 1] and row["operations_per_second"] == 1000


def test_failure_does_not_create_fake_zero_latency():
    def fail():
        raise RuntimeError("synthetic failure")
    row = measure(fail, name="failed", device="cpu", warmup=1, repetitions=2, iterations=1, deadline=Deadline(110))
    assert row["status"] == "failed" and "synthetic failure" in row["error"]
    assert row["completed_samples"] == 0 and row["latency_ms"]["mean"] is None
    assert row["operations_per_second"] is None


def test_deadline_preserves_partial_measurements():
    class Limited:
        def __init__(self):
            self.calls = 0
        def check(self):
            self.calls += 1
            if self.calls > 2:
                raise TimeoutError("bounded fixture deadline")
    row = measure(lambda: None, name="partial", device="cpu", warmup=1, repetitions=2,
                  iterations=2, deadline=Limited(), clock=FakeClock())
    assert row["status"] == "budget_exhausted" and row["completed_samples"] == 1
    assert row["repetitions_completed"] == 0 and row["latency_ms"]["mean"] == 1


def test_deterministic_schema_derived_inputs(tiny_setup, tiny_config):
    before = np.random.get_state()
    a = synthetic_inputs(tiny_setup.candidate.schema, 4, tiny_config, 2)
    b = synthetic_inputs(tiny_setup.candidate.schema, 4, tiny_config, 2)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[3] == b[3]
    for left, right in zip(a[2], b[2]):
        np.testing.assert_array_equal(left.observation, right.observation)
        assert (left.action, left.reward, left.terminated) == (right.action, right.reward, right.terminated)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])
    assert synthetic_inputs(tiny_setup.candidate.schema, 4, replace(tiny_config, seed=101), 2)[3] != a[3]


def test_input_dimensions_are_not_hardcoded(tiny_config):
    schema = ObservationSchema("synthetic-one-v1", ("synthetic_lane",),
                               (FeatureSpec("vehicle_count", "synthetic_lane", 0, 10, "vehicles",
                                            normalization=NormalizationSpec("scale", scale=2)),), "float32", None, True)
    values, mask, transitions, _ = synthetic_inputs(schema, 2, tiny_config, 2)
    assert values.shape == (3, 1) and mask.shape == (2,)
    assert all(item.observation.shape == (1,) for item in transitions)
    with pytest.raises(BenchmarkError, match="fixture limit"):
        synthetic_inputs(schema, 2, tiny_config, 9)


@pytest.mark.parametrize("actual,close,actions", [([[1, 2, 99]], True, True), ([[1, 2.000001, 99]], True, True),
                                               ([[1, 3, 99]], False, True), ([[3, 2, 99]], False, False)])
def test_numerical_comparison_with_mask(actual, close, actions):
    result = compare_outputs(np.array([[1., 2., 99.]]), np.array(actual), np.array([True, True, False]), BenchmarkConfig())
    assert result["finite"] and result["allclose"] is close and result["masked_actions_equal"] is actions


def test_nonfinite_and_invalid_numerical_inputs():
    result = compare_outputs(np.array([[1., 2.]]), np.array([[np.nan, 2.]]), np.array([True, True]), BenchmarkConfig())
    assert not result["finite"] and result["max_absolute_difference"] is None
    with pytest.raises(BenchmarkError):
        compare_outputs(np.ones((1, 2)), np.ones((2, 2)), np.ones(2, dtype=bool), BenchmarkConfig())
    with pytest.raises(BenchmarkError):
        compare_outputs(np.ones((1, 2)), np.ones((1, 2)), np.zeros(2, dtype=bool), BenchmarkConfig())


def test_unavailable_resource_measurements_are_none(monkeypatch):
    monkeypatch.setattr(bench, "_command", lambda args: (None, "synthetic API restriction"))
    def unavailable(*args):
        raise OSError("synthetic restriction")
    monkeypatch.setattr(bench.resource, "getrusage", unavailable)
    values = memory_snapshot("cpu")
    assert values["process_rss_bytes"] is None and values["process_peak_rss_bytes"] is None
    assert values["mps_allocated_bytes"] is None and values["mps_driver_bytes"] is None
    assert values["process_peak_rss_error"] and values["mps_memory_error"]


def test_mps_resource_apis_preserve_available_fields(monkeypatch):
    monkeypatch.setattr(bench, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 123)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 456)
    def unavailable():
        raise RuntimeError("not supported")
    monkeypatch.setattr(torch.mps, "recommended_max_memory", unavailable)
    values = memory_snapshot("mps")
    assert values["mps_allocated_bytes"] == 123 and values["mps_driver_bytes"] == 456
    assert values["mps_recommended_max_bytes"] is None and values["mps_memory_error"]


def test_bounded_cpu_run_and_output_schema(tiny_setup, tiny_config, tmp_path):
    random_before, torch_before = random.getstate(), torch.get_rng_state().clone()
    result = run_benchmark(tiny_setup, tiny_config)
    assert result["schema_version"] == bench.VERSION and result["status"] == "completed", result.get("failure") or result["devices"]
    device = result["devices"][0]
    assert device["device"] == "cpu" and device["numerical"]["allclose"] and device["service_action_matches_reference"]
    names = {item["name"] for item in device["cases"]}
    assert names == {"network_single_resident", "network_batch_resident", "host_copy_to_device", "network_masked_action", "inference_service_predict", "trusted_artifact_load", "optimizer_update"}
    assert all(item["completed_samples"] == 2 and item["status"] == "completed" for item in device["cases"])
    assert device["optimizer_steps_including_warmup"] == 3
    assert device["training_initial_weights_sha256"] == result["artifact_fixture"]["weights_sha256"]
    assert random.getstate() == random_before and torch.equal(torch.get_rng_state(), torch_before)
    path = save_benchmark(result, tmp_path / "benchmark")
    assert json.loads(path.read_text())["schema_version"] == bench.VERSION
    before = path.read_bytes()
    with pytest.raises(BenchmarkError):
        save_benchmark(result, path.parent)
    assert path.read_bytes() == before
    with pytest.raises(BenchmarkError, match="ignored"):
        save_benchmark(result, Path(__file__).resolve().parents[2] / "unignored-benchmark-output")


def test_unavailable_mps_never_substitutes_cpu(tiny_setup, tiny_config, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    result = run_benchmark(tiny_setup, replace(tiny_config, devices=("mps",)))
    assert result["status"] == "incomplete" and len(result["devices"]) == 1
    device = result["devices"][0]
    assert device["device"] == "mps" and device["cases"] == []
    assert "no CPU fallback" in device["error"]


def test_setup_failure_is_reported(tiny_setup, tiny_config, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("synthetic fixture failure")
    monkeypatch.setattr(bench.Trainer, "run", fail)
    result = run_benchmark(tiny_setup, tiny_config)
    assert result["status"] == "failed" and "synthetic fixture failure" in result["failure"]


@pytest.mark.parametrize("report", [{}, {"schema_version": bench.VERSION}, {"schema_version": "future"}])
def test_bad_report_schema_rejected(report, tmp_path):
    with pytest.raises(BenchmarkError):
        save_benchmark(report, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
