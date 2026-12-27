from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.dqn import DQNConfig, QNetwork, load_dqn_config, resolve_device
from rl_engine.errors import ConfigurationError, DependencyError, DQNError, ObservationError


SOURCE = Path(__file__).resolve().parents[2] / "configs" / "dqn_candidate.toml"


def test_candidate_configuration_and_epsilon_schedules(dqn_config):
    loaded = load_dqn_config(SOURCE)
    assert loaded.hidden_layers == (128, 128)
    assert (loaded.batch_size, loaded.minimum_replay_size, loaded.replay_capacity) == (64, 1000, 100000)
    assert loaded.device == "cpu" and loaded.to_metadata()["algorithm"] == "standard_dqn"
    assert dqn_config.epsilon_at(0) == 1
    assert dqn_config.epsilon_at(5) == pytest.approx(0.525)
    assert dqn_config.epsilon_at(10) == dqn_config.epsilon_at(100) == 0.05
    exponential = replace(dqn_config, epsilon_schedule="exponential")
    assert exponential.epsilon_at(5) == pytest.approx(np.sqrt(0.05))
    assert exponential.epsilon_at(10) == 0.05
    assert replace(exponential, epsilon_start=0, epsilon_minimum=0).epsilon_at(3) == 0


@pytest.mark.parametrize("changes", [
    dict(hidden_layers=()), dict(hidden_layers=(True, 8)), dict(activation="softmax"),
    dict(optimizer="sgd"), dict(learning_rate=0), dict(gamma=1.1), dict(gamma=float("nan")),
    dict(batch_size=3), dict(replay_capacity=1), dict(minimum_replay_size=1),
    dict(epsilon_start=0.01), dict(epsilon_decay_steps=0), dict(epsilon_schedule="unknown"),
    dict(target_update_interval=0), dict(gradient_clip_norm=float("inf")), dict(device="cuda"),
])
def test_invalid_dqn_ranges_and_cross_parameters(dqn_config, changes):
    with pytest.raises(ConfigurationError):
        replace(dqn_config, **changes)


def test_configuration_file_errors_are_controlled(tmp_path):
    for content in ('[dqn]\nepsilon_schedule = "linear"\n', '[dqn]\ninvalid = 3\n', 'broken = ['):
        path = tmp_path / "invalid.toml"
        path.write_text(content)
        with pytest.raises(ConfigurationError):
            load_dqn_config(path)
    with pytest.raises(ConfigurationError):
        load_dqn_config(tmp_path / "missing.toml")


@pytest.mark.parametrize("dimension,actions,hidden", [(2, 3, (4,)), (5, 2, (8, 4))])
def test_dynamic_network_cpu_forward_backward_and_numpy_bridge(dimension, actions, hidden):
    network = QNetwork(dimension, actions, hidden, seed=101)
    inputs = torch.from_numpy(np.ones((4, dimension), dtype=np.float32))
    output = network(inputs)
    assert output.shape == (4, actions) and network(inputs[0]).shape == (actions,)
    output.square().mean().backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in network.parameters())
    assert np.isfinite(output.detach().numpy()).all()
    assert isinstance(network.layers[-1], torch.nn.Linear)
    assert not any(isinstance(module, torch.nn.Softmax) for module in network.modules())


def test_network_reproducibility_without_global_cpu_rng_mutation():
    before = torch.random.get_rng_state().clone()
    one = QNetwork(2, 3, (8,), seed=101)
    two = QNetwork(2, 3, (8,), seed=101)
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(torch.equal(left, right) for left, right in zip(one.parameters(), two.parameters()))
    different = QNetwork(2, 3, (8,), seed=202)
    assert any(not torch.equal(left, right) for left, right in zip(one.parameters(), different.parameters()))


def test_network_rejects_invalid_shapes_dtypes_and_numerics():
    network = QNetwork(2, 3, (8,), seed=101)
    for values in (torch.ones(3), torch.ones(1, 1, 2), torch.empty(0, 2), torch.ones(2, dtype=torch.float64),
                   torch.tensor([1.0, float("nan")]), torch.tensor([float("inf"), 0])):
        with pytest.raises(ObservationError):
            network(values)
    with torch.no_grad():
        network.layers[-1].bias.fill_(float("inf"))
    with pytest.raises(DQNError, match="non-finite"):
        network(torch.ones(2))


def test_explicit_unavailable_device_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(DependencyError, match="no CPU fallback"):
        resolve_device("mps")
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ConfigurationError):
        resolve_device("cuda")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable in this execution environment; CPU is verified separately")
def test_mps_network_forward_and_backward():
    device = resolve_device("mps")
    network = QNetwork(2, 3, (8,), seed=101).to(device)
    output = network(torch.ones((2, 2), dtype=torch.float32, device=device))
    output.square().mean().backward()
    torch.mps.synchronize()
    assert output.device.type == "mps"
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in network.parameters())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable in this execution environment; CPU is verified separately")
def test_explicit_mps_agent_action_and_optimizer(make_agent, dqn_config, make_transition):
    agent = make_agent(config=replace(dqn_config, device="mps"))
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    assert agent.online.device.type == agent.target.device.type == "mps"
    selected = agent.predict(np.array([1, 0], dtype=np.float32), np.array([True, False, True]))
    assert selected in (0, 2)
    metrics = agent.optimize()
    torch.mps.synchronize()
    assert np.isfinite(metrics.loss) and metrics.optimizer_step == 1
