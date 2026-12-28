"""Bounded synthetic CPU/MPS measurements of existing, validated DQN operations.

No traffic performance, production model, profiler dependency or system tuning.
"""

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import tempfile
import time

import numpy as np
import torch

from .analysis import describe, to_data
from .artifacts import load_artifact
from .dqn import DQNAgent, QNetwork, ReplayTransition, load_dqn_config, resolve_device
from .environment import EpisodeContext
from .errors import AIError
from .inference import EncodedObservation, InferenceService, ValidationContract
from .output_paths import create_output_directory
from .training import Trainer, load_training_config
from .training.checkpoint import git_metadata, isolated_rng
from .training.synthetic import synthetic_factory

VERSION = "ai-cpu-mps-benchmark-v1"
ROOT = Path(__file__).resolve().parents[1]


class BenchmarkError(AIError, ValueError):
    """Invalid benchmark settings, inputs or output; never a fallback result."""


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 100
    devices: tuple[str, ...] = ("cpu", "mps")
    batch_sizes: tuple[int, ...] = (1, 16, 64, 128)
    warmup: int = 10
    repetitions: int = 5
    iterations: int = 20
    training_warmup: int = 3
    training_iterations: int = 5
    load_warmup: int = 1
    load_iterations: int = 3
    max_wall_seconds: float = 110.0
    max_replay_transitions: int = 4096
    rtol: float = 1e-4
    atol: float = 1e-5

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise BenchmarkError("Benchmark seed must lie in [0, 2**63)")
        if not isinstance(self.devices, tuple) or not self.devices or any(item not in ("cpu", "mps") for item in self.devices) or len(set(self.devices)) != len(self.devices):
            raise BenchmarkError("Explicit distinct cpu/mps devices required")
        if not isinstance(self.batch_sizes, tuple) or not self.batch_sizes or any(type(item) is not int or not 1 <= item <= 1024 for item in self.batch_sizes) or len(set(self.batch_sizes)) != len(self.batch_sizes):
            raise BenchmarkError("Batch sizes must be distinct positive integers <=1024")
        for name in ("warmup", "repetitions", "iterations", "training_warmup", "training_iterations", "load_warmup", "load_iterations"):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 100:
                raise BenchmarkError(f"{name} must be an integer in [1,100]")
        if self.repetitions < 2 or max(self.iterations, self.training_iterations, self.load_iterations) * self.repetitions > 1000:
            raise BenchmarkError("Use >=2 repetitions and <=1000 samples per case")
        if type(self.max_replay_transitions) is not int or not 1 <= self.max_replay_transitions <= 10000:
            raise BenchmarkError("Replay fixture limit must lie in [1,10000]")
        for name in ("max_wall_seconds", "rtol", "atol"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise BenchmarkError(f"{name} must be finite and positive")
        if self.max_wall_seconds > 120:
            raise BenchmarkError("Complete benchmark wall budget must be <=120 seconds")


class Deadline:
    def __init__(self, seconds, clock=time.perf_counter_ns):
        self.clock = clock
        self.start = clock()
        self.limit = seconds

    def check(self):
        if self.elapsed >= self.limit:
            raise TimeoutError("Benchmark wall-time budget exhausted")

    @property
    def elapsed(self):
        return (self.clock() - self.start) / 1e9


def synchronize(device):
    if str(device) == "mps":
        torch.mps.synchronize()


def measure(operation, *, name, device, warmup, repetitions, iterations, deadline,
            batch_size=1, clock=time.perf_counter_ns, sync=synchronize):
    """Each sample includes one operation and its post-operation device barrier."""
    samples, rep_means = [], []
    completed_warmup = 0
    warmup_start = clock()
    measurement_start = None
    status, error = "completed", None
    try:
        for _ in range(warmup):
            deadline.check()
            sync(device)
            result = operation()
            sync(device)
            completed_warmup += 1
            del result
        measurement_start = clock()
        warmup_end = measurement_start
        for _ in range(repetitions):
            repetition = []
            for _ in range(iterations):
                deadline.check()
                sync(device)
                start = clock()
                result = operation()
                sync(device)
                elapsed = (clock() - start) / 1e6
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise BenchmarkError("Timer did not produce a positive finite duration")
                samples.append(elapsed)
                repetition.append(elapsed)
                del result
            rep_means.append(describe(repetition, ()).mean)
    except TimeoutError as exc:
        status, error = "budget_exhausted", str(exc)
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    end = clock()
    if measurement_start is None:
        warmup_end = end
    stats = describe(samples, (0.95,))
    mean = stats.mean
    return {"name": name, "device": str(device), "batch_size": batch_size,
            "status": status, "error": error, "warmups_completed": completed_warmup,
            "requested_samples": repetitions * iterations, "completed_samples": len(samples),
            "repetitions_requested": repetitions, "repetitions_completed": len(rep_means),
            "iterations_per_repetition": iterations, "warmup_elapsed_s": (warmup_end - warmup_start) / 1e9,
            "measurement_wall_s": (end - measurement_start) / 1e9 if measurement_start is not None else None,
            "timed_operations_s": sum(samples) / 1000, "latency_ms": to_data(stats),
            "repetition_mean_ms": rep_means, "operations_per_second": 1000 / mean if mean is not None else None,
            "items_per_second": batch_size * 1000 / mean if mean is not None else None}


def _command(arguments):
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip(), None
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def environment_info():
    hardware, errors = {}, {}
    for name in ("machdep.cpu.brand_string", "hw.memsize", "hw.ncpu", "hw.physicalcpu", "hw.logicalcpu"):
        value, error = _command(["sysctl", "-n", name])
        hardware[name] = int(value) if value is not None and value.isdigit() else value
        if error:
            errors[name] = error
    macos, macos_error = _command(["sw_vers"])
    power, power_error = _command(["pmset", "-g", "batt"])
    return {"hardware": hardware, "hardware_errors": errors, "macos": macos, "macos_error": macos_error,
            "platform": platform.platform(), "architecture": platform.machine(), "python": platform.python_version(),
            "pytorch": str(torch.__version__), "numpy": np.__version__, "mps_available": torch.backends.mps.is_available(),
            "available_cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(), "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "power_status": power, "power_error": power_error, "timer": vars(time.get_clock_info("perf_counter"))}


def memory_snapshot(device):
    peak_bytes, peak_error = None, None
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(peak if platform.system() == "Darwin" else peak * 1024)
    except (OSError, ValueError, AttributeError) as exc:
        peak_error = f"{type(exc).__name__}: {exc}"
    rss, rss_error = _command(["ps", "-o", "rss=", "-p", str(os.getpid())])
    values = {"process_rss_bytes": int(rss) * 1024 if rss is not None and rss.isdigit() else None,
              "process_peak_rss_bytes": peak_bytes, "process_peak_rss_error": peak_error, "process_rss_error": rss_error,
              "mps_allocated_bytes": None, "mps_driver_bytes": None, "mps_recommended_max_bytes": None,
              "mps_memory_error": "not an MPS device" if str(device) != "mps" else None}
    if str(device) == "mps":
        try:
            synchronize(device)
            errors = {}
            for key, function in (("mps_allocated_bytes", "current_allocated_memory"),
                                  ("mps_driver_bytes", "driver_allocated_memory"),
                                  ("mps_recommended_max_bytes", "recommended_max_memory")):
                try:
                    values[key] = getattr(torch.mps, function)()
                except Exception as exc:
                    errors[key] = f"{type(exc).__name__}: {exc}"
            if errors:
                values["mps_memory_error"] = errors
        except Exception as exc:
            values["mps_memory_error"] = f"{type(exc).__name__}: {exc}"
    return values


def synthetic_inputs(schema, action_count, config, replay_count):
    if replay_count > config.max_replay_transitions:
        raise BenchmarkError("Configured replay minimum exceeds benchmark fixture limit; hyperparameters were not changed")
    rng = np.random.default_rng(config.seed)
    count = max(config.batch_sizes) + 1
    vectors = np.zeros((count, schema.dimension), dtype=schema.dtype)
    offset = 0
    for feature in schema.features:
        if feature.encoding == "one_hot":
            choices = rng.integers(0, feature.dimension, size=count)
            vectors[np.arange(count), offset + choices] = 1
        else:
            lower, upper = feature.bounds()[0]
            if not math.isfinite(lower) or not math.isfinite(upper):
                raise BenchmarkError("Synthetic benchmarks require finite configured observation bounds")
            vectors[:, offset] = rng.uniform(lower, upper, size=count)
        offset += feature.dimension
    for vector in vectors:
        schema.validate_vector(vector)
    full_mask = np.ones(action_count, dtype=bool)
    partial_mask = full_mask.copy()
    if action_count > 1:
        partial_mask[-1] = False
    transitions = []
    for index in range(replay_count):
        terminal = index % 4 == 0
        transitions.append(ReplayTransition(vectors[index % count].copy(), int(rng.integers(action_count)),
                                            float(rng.uniform(-1, 1)), vectors[(index + 1) % count].copy(),
                                            terminal, False, full_mask.copy(), full_mask.copy(),
                                            "final" if terminal else "step"))
    digest = hashlib.sha256(vectors.tobytes() + partial_mask.tobytes())
    for item in transitions:
        digest.update(json.dumps([item.action, item.reward, item.terminated], separators=(",", ":")).encode())
    return vectors, partial_mask, tuple(transitions), digest.hexdigest()


def compare_outputs(reference, actual, mask, config):
    reference, actual = np.asarray(reference), np.asarray(actual)
    if reference.shape != actual.shape or reference.ndim != 2 or reference.shape[-1] != len(mask):
        raise BenchmarkError("Numerical comparison shape mismatch")
    if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 1 or not mask.any():
        raise BenchmarkError("Numerical comparison requires a non-empty boolean action mask")
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        return {"finite": False, "allclose": False, "masked_actions_equal": False,
                "max_absolute_difference": None, "rtol": config.rtol, "atol": config.atol}
    actions_a = np.where(mask, reference, -np.inf).argmax(axis=1)
    actions_b = np.where(mask, actual, -np.inf).argmax(axis=1)
    return {"finite": True, "allclose": bool(np.allclose(reference, actual, rtol=config.rtol, atol=config.atol)),
            "masked_actions_equal": bool(np.array_equal(actions_a, actions_b)),
            "action_mismatch_count": int(np.count_nonzero(actions_a != actions_b)),
            "max_absolute_difference": float(np.max(np.abs(reference - actual))),
            "rtol": config.rtol, "atol": config.atol}


def load_benchmark_setup():
    setup = load_training_config(ROOT / "configs/training_synthetic.toml")
    dqn = load_dqn_config(ROOT / "configs/dqn_candidate.toml")
    return replace(setup, training=replace(setup.training, dqn=dqn, device=dqn.device,
                                          replay_warmup=dqn.minimum_replay_size))


def _validation_contract(run):
    return ValidationContract(run.episodes, run.max_episode_steps, run.validation_every_episodes,
                              run.validation_pairs, run.is_synthetic, run.model_selection_metric,
                              run.model_selection_direction)


def _weights_digest(weights):
    digest = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def run_benchmark(setup, config: BenchmarkConfig) -> dict:
    if not isinstance(config, BenchmarkConfig) or not setup.training.is_synthetic or not setup.candidate.schema.is_synthetic:
        raise BenchmarkError("Benchmark requires typed configuration and an explicitly synthetic candidate")
    if setup.training.dqn.minimum_replay_size > config.max_replay_transitions:
        raise BenchmarkError("Replay minimum exceeds bounded benchmark limit")
    deadline = Deadline(config.max_wall_seconds)
    report = {"schema_version": VERSION, "is_synthetic": True, "configuration": asdict(config),
              "git": git_metadata(ROOT), "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": environment_info(), "candidate": setup.candidate.to_metadata(),
              "dqn": setup.training.dqn.to_metadata(), "devices": [], "failure": None}
    # RNG isolation covers fixture generation/training internals as well as runs.
    with isolated_rng(), tempfile.TemporaryDirectory(prefix="ai-p44-fixture-") as temporary:
        try:
            deadline.check()
            fixture_setup = replace(setup, training=replace(setup.training, output_directory=Path(temporary),
                                    device="cpu", dqn=replace(setup.training.dqn, device="cpu")))
            trainer = Trainer(fixture_setup, synthetic_factory(fixture_setup))
            artifact_run = trainer.run(episode_budget=2)
            path = Path(artifact_run["best_artifact"])
            payload = load_artifact(path, "inference")
            weights = payload["weights"]
            report["artifact_fixture"] = {"source": "two bounded scripted mock episodes; not traffic training",
                                           "environment_steps": artifact_run["environment_steps"],
                                           "optimizer_steps": artifact_run["optimizer_steps"],
                                           "weights_sha256": _weights_digest(weights)}
            del trainer
            schema, actions = setup.candidate.schema, setup.candidate.reward.actions
            vectors, mask, transitions, digest = synthetic_inputs(schema, actions.count, config, setup.training.dqn.minimum_replay_size)
            report["inputs"] = {"sha256": digest, "observation_dimension": schema.dimension,
                                 "action_count": actions.count, "replay_count": len(transitions),
                                 "encoded_dtype": schema.dtype, "network_dtype": "float32"}
            reference = QNetwork(schema.dimension, actions.count, setup.training.dqn.hidden_layers, seed=0)
            reference.load_state_dict(weights)
            reference.eval().requires_grad_(False)
            with torch.inference_mode():
                expected = reference(torch.from_numpy(vectors.astype(np.float32))).cpu().numpy()
            for device_name in config.devices:
                device_report = {"device": device_name, "status": "completed", "error": None, "cases": []}
                report["devices"].append(device_report)
                try:
                    deadline.check()
                    device = resolve_device(device_name)
                    device_report["memory_before"] = memory_snapshot(device)
                    setup_start = time.perf_counter_ns()
                    service = InferenceService(setup.candidate, setup.training.dqn, _validation_contract(setup.training), device=device_name)
                    service.load_model(path)
                    model = QNetwork(schema.dimension, actions.count, setup.training.dqn.hidden_layers, seed=0)
                    model.load_state_dict(weights)
                    model.to(device).eval().requires_grad_(False)
                    resident = torch.from_numpy(vectors.astype(np.float32)).to(device)
                    single = resident[0]
                    torch_mask = torch.from_numpy(mask).to(device)
                    synchronize(device)
                    device_report["initialization_elapsed_s"] = (time.perf_counter_ns() - setup_start) / 1e9

                    def case(operation, name, *, batch_size=1, warmup=None, iterations=None):
                        result = measure(operation, name=name, device=device_name,
                                         warmup=config.warmup if warmup is None else warmup,
                                         repetitions=config.repetitions, iterations=config.iterations if iterations is None else iterations,
                                         deadline=deadline, batch_size=batch_size)
                        device_report["cases"].append(result)
                        if result["status"] == "budget_exhausted":
                            raise TimeoutError(result["error"])
                        return result

                    with torch.inference_mode():
                        actual = model(resident).cpu().numpy()
                        device_report["numerical"] = compare_outputs(expected, actual, mask, config)
                        prediction = service.predict(EncodedObservation(vectors[0], schema.output_version), mask, include_q_values=True)
                        device_report["service_action_matches_reference"] = prediction.selected_action_index == int(np.where(mask, expected[0], -np.inf).argmax())
                        device_report["service_q_values_allclose"] = bool(np.allclose(prediction.q_values, expected[0], rtol=config.rtol, atol=config.atol))
                        case(lambda: model(single), "network_single_resident")
                        for size in config.batch_sizes:
                            batch = resident[:size]
                            host = torch.from_numpy(vectors[:size].astype(np.float32))
                            case(lambda batch=batch: model(batch), "network_batch_resident", batch_size=size)
                            case(lambda host=host: host.to(device, copy=True), "host_copy_to_device", batch_size=size)
                        case(lambda: model(single).masked_fill(~torch_mask, -torch.inf).argmax().item(), "network_masked_action")
                    case(lambda: service.predict(EncodedObservation(vectors[0], schema.output_version), mask), "inference_service_predict")
                    case(lambda: service.load_model(path), "trusted_artifact_load", warmup=config.load_warmup, iterations=config.load_iterations)
                    deadline.check()
                    agent_start = time.perf_counter_ns()
                    agent = DQNAgent(schema, actions, replace(setup.training.dqn, device=device_name),
                                     protocol=setup.ai.experiment_protocol, context=EpisodeContext.TRAINING,
                                     seed=setup.training.agent_seed)
                    agent.online.load_state_dict(weights)
                    agent.target.load_state_dict(weights)
                    for transition in transitions:
                        agent.remember(transition)
                    device_report["training_initial_weights_sha256"] = _weights_digest(agent.online.state_dict())
                    device_report["training_replay_rng_before"] = to_data(agent.replay.state_dict()["rng_state"])
                    synchronize(device)
                    device_report["training_initialization_elapsed_s"] = (time.perf_counter_ns() - agent_start) / 1e9
                    case(agent.optimize, "optimizer_update", batch_size=setup.training.dqn.batch_size,
                         warmup=config.training_warmup, iterations=config.training_iterations)
                    device_report["optimizer_steps_including_warmup"] = agent.optimizer_steps
                    device_report["training_replay_rng_after"] = to_data(agent.replay.state_dict()["rng_state"])
                    device_report["memory_after"] = memory_snapshot(device)
                    if any(item["status"] != "completed" for item in device_report["cases"]):
                        device_report["status"] = "failed"
                    numerical = device_report["numerical"]
                    if not (numerical["finite"] and numerical["allclose"] and numerical["masked_actions_equal"]
                            and device_report["service_action_matches_reference"] and device_report["service_q_values_allclose"]):
                        device_report["status"] = "numerical_discrepancy"
                    del agent, service, model, resident, single, batch, host, torch_mask
                except TimeoutError as exc:
                    device_report.update(status="budget_exhausted", error=str(exc))
                    break
                except Exception as exc:
                    device_report.update(status="failed_or_unavailable", error=f"{type(exc).__name__}: {exc}")
            report["status"] = "completed" if len(report["devices"]) == len(config.devices) and all(item["status"] == "completed" for item in report["devices"]) else "incomplete"
        except Exception as exc:
            report.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
    report["wall_elapsed_s"] = deadline.elapsed
    report["timed_operations_s"] = sum(case["timed_operations_s"] for device in report["devices"] for case in device["cases"])
    report["load_average_end"] = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    return report


def save_benchmark(report, directory):
    if (not isinstance(report, dict) or report.get("schema_version") != VERSION
            or not {"status", "environment", "configuration", "devices", "wall_elapsed_s"} <= set(report)
            or report["status"] not in ("completed", "incomplete", "failed")
            or not isinstance(report["devices"], list)):
        raise BenchmarkError("Unsupported benchmark report")
    try:
        data = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    except (ValueError, TypeError) as exc:
        raise BenchmarkError(f"Benchmark report is not finite JSON: {exc}") from exc
    directory = create_output_directory(directory, BenchmarkError)
    with (directory / "benchmark.json").open("x", encoding="utf-8") as file:
        file.write(data)
    return directory / "benchmark.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--devices", nargs="+", choices=("cpu", "mps"), default=["cpu", "mps"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--max-wall-seconds", type=float, default=110)
    args = parser.parse_args(argv)
    config = BenchmarkConfig(devices=tuple(args.devices), warmup=args.warmup, iterations=args.iterations,
                             repetitions=args.repetitions, max_wall_seconds=args.max_wall_seconds)
    report = run_benchmark(load_benchmark_setup(), config)
    path = save_benchmark(report, args.output_dir)
    print(json.dumps({"status": report["status"], "report": str(path), "wall_elapsed_s": report["wall_elapsed_s"]}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
