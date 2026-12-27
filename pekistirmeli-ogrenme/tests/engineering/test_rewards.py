from dataclasses import replace

import pytest

from rl_engine.adapters.contract import RequestStatus
from rl_engine.errors import ConfigurationError, ObservationError, RewardError
from rl_engine.rewards import CandidateWeightedReward


def test_individual_components_and_weighted_candidate(candidate, candidate_transition):
    previous, transition = candidate_transition
    result = CandidateWeightedReward(candidate.reward).calculate_details(previous, transition)
    components = result.to_info()["components"]
    assert {name: term["raw_value"] for name, term in components.items()} == {
        "waiting": 16, "queue": 24, "throughput": 3, "switching": 0}
    assert components["waiting"]["unit"] == "seconds"
    assert components["queue"]["aggregation"] == "sum"
    assert components["throughput"]["measurement_mode"] == "cumulative"
    assert result.total == pytest.approx(-0.1 * 16 - 0.2 * 24 + 1.5 * 3)
    assert result.total == CandidateWeightedReward(candidate.reward).calculate(previous, transition)


def test_cumulative_counters_are_differenced_each_decision(candidate, candidate_transition, candidate_adapter):
    previous, first = candidate_transition
    candidate_adapter.request_action(2)
    second = candidate_adapter.advance()
    reward = CandidateWeightedReward(candidate.reward)
    one = reward.calculate_details(previous, first)
    two = reward.calculate_details(first.observation, second)
    components = two.to_info()["components"]
    assert components["waiting"]["raw_value"] == 24
    assert components["throughput"]["raw_value"] == 2
    assert components["switching"]["raw_value"] == 1
    assert two.total == pytest.approx(-1.7)
    assert one.to_info()["components"]["waiting"]["raw_value"] + components["waiting"]["raw_value"] == 8 * (15 - 10)


def test_interval_and_cumulative_modes_are_explicit(candidate, candidate_transition, candidate_adapter):
    _, first = candidate_transition
    candidate_adapter.request_action(2)
    second = candidate_adapter.advance()
    config = replace(candidate.reward, waiting=replace(candidate.reward.waiting, measurement_mode="interval"),
                     throughput=replace(candidate.reward.throughput, measurement_mode="interval"))
    interval = replace(second.observation,
                       lanes=tuple(replace(lane, waiting_seconds=3) for lane in second.observation.lanes),
                       throughput_vehicles=2,
                       measurement_window=replace(second.observation.measurement_window, start_seconds=1))
    result = CandidateWeightedReward(config).calculate_details(first.observation, replace(second, observation=interval))
    assert result.total == pytest.approx(-1.7)
    with pytest.raises(RewardError, match="decision interval"):
        CandidateWeightedReward(config).calculate(first.observation, second)
    with pytest.raises(RewardError, match="common origin"):
        CandidateWeightedReward(candidate.reward).calculate(first.observation, replace(second, observation=interval))


def test_weight_aggregation_and_disabled_components(candidate, candidate_transition):
    previous, transition = candidate_transition
    config = replace(candidate.reward, waiting=replace(candidate.reward.waiting, weight=2, aggregation="mean"),
                     queue=replace(candidate.reward.queue, weight=0), throughput=replace(candidate.reward.throughput, enabled=False),
                     switching=replace(candidate.reward.switching, enabled=False))
    missing = replace(transition.observation, throughput_vehicles=None, current_target_green_phase=None)
    result = CandidateWeightedReward(config).calculate_details(previous, replace(transition, observation=missing, feedback=None))
    assert result.total == -4
    assert result.to_info()["components"]["throughput"]["raw_value"] is None
    assert result.to_info()["components"]["queue"]["raw_value"] == 24  # Zero weight is not disabled.
    disabled = replace(config, **{name: replace(getattr(config, name), enabled=False) for name in ("waiting", "queue", "throughput", "switching")})
    empty = replace(missing, queue_unit=None,
                    lanes=tuple(replace(lane, queue_length=None, waiting_seconds=None) for lane in missing.lanes))
    zero = CandidateWeightedReward(disabled).calculate_details(previous, replace(transition, observation=empty, feedback=None))
    assert zero.total == 0 and all(term.raw_value is None for term in zero.components)


def test_switching_uses_applied_feedback_not_requested_target(candidate, candidate_transition):
    previous, transition = candidate_transition
    reward = CandidateWeightedReward(candidate.reward)
    assert transition.feedback.requested.target_green_phase == 3
    assert reward.calculate_details(previous, transition).to_info()["components"]["switching"]["raw_value"] == 0
    maintained = replace(transition, feedback=replace(transition.feedback, status=RequestStatus.OVERRIDDEN, applied_target_green_phase=0))
    assert reward.calculate_details(previous, maintained).to_info()["components"]["switching"]["raw_value"] == 0
    rejected = replace(transition, feedback=replace(transition.feedback, status=RequestStatus.REJECTED))
    assert reward.calculate_details(previous, rejected).to_info()["components"]["switching"]["raw_value"] == 0
    applied = replace(transition, observation=replace(transition.observation, current_target_green_phase=3, current_signal_phase=3),
                      feedback=replace(transition.feedback, status=RequestStatus.APPLIED, applied_target_green_phase=3))
    assert reward.calculate_details(previous, applied).to_info()["components"]["switching"]["raw_value"] == 1
    switched_obs = replace(transition.observation, current_target_green_phase=6, current_signal_phase=6)
    switched = replace(transition, observation=switched_obs,
                       feedback=replace(transition.feedback, status=RequestStatus.OVERRIDDEN, applied_target_green_phase=6))
    assert reward.calculate_details(previous, switched).to_info()["components"]["switching"]["raw_value"] == 1
    with pytest.raises(RewardError, match="without verified"):
        reward.calculate(previous, replace(transition, observation=switched_obs))
    with pytest.raises(RewardError, match="disagree"):
        reward.calculate(previous, replace(switched, feedback=replace(switched.feedback, applied_target_green_phase=3)))


def test_missing_or_invalid_reward_measurements_are_not_fabricated(candidate, candidate_transition):
    previous, transition = candidate_transition
    reward = CandidateWeightedReward(candidate.reward)
    bad_observations = [
        replace(transition.observation, throughput_vehicles=None),
        replace(transition.observation, current_target_green_phase=None),
        replace(transition.observation, queue_unit="meters"),
        replace(transition.observation, schema_version="incompatible"),
        replace(transition.observation, lanes=tuple(reversed(transition.observation.lanes))),
        replace(transition.observation, lanes=(replace(transition.observation.lanes[0], waiting_seconds=None), *transition.observation.lanes[1:])),
        replace(transition.observation, measurement_window=replace(transition.observation.measurement_window, end_seconds=0)),
    ]
    for observation in bad_observations:
        with pytest.raises(RewardError):
            reward.calculate(previous, replace(transition, observation=observation))
    with pytest.raises(RewardError, match="feedback"):
        reward.calculate(previous, replace(transition, feedback=None))
    with pytest.raises(ObservationError):
        replace(transition.observation, throughput_vehicles=float("inf"))


def test_counter_resets_and_nonfinite_weighted_results_are_errors(candidate, candidate_transition):
    previous, transition = candidate_transition
    reward = CandidateWeightedReward(candidate.reward)
    decreased = replace(transition.observation, lanes=(replace(transition.observation.lanes[0], waiting_seconds=9), *transition.observation.lanes[1:]))
    with pytest.raises(RewardError, match="per-lane counter decreased"):
        reward.calculate(previous, replace(transition, observation=decreased))
    with pytest.raises(RewardError, match="throughput counter decreased"):
        reward.calculate(previous, replace(transition, observation=replace(transition.observation, throughput_vehicles=99)))
    huge = replace(candidate.reward, waiting=replace(candidate.reward.waiting, weight=1e308))
    with pytest.raises(RewardError, match="overflow"):
        CandidateWeightedReward(huge).calculate(previous, transition)


def test_invalid_reward_configuration_is_rejected(candidate):
    for weight in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ConfigurationError):
            replace(candidate.reward.waiting, weight=weight)
    with pytest.raises(ConfigurationError, match="waiting"):
        replace(candidate.reward, waiting=replace(candidate.reward.waiting, measurement_mode="snapshot"))
    with pytest.raises(ConfigurationError, match="queue"):
        replace(candidate.reward, queue=replace(candidate.reward.queue, aggregation="total"))
    with pytest.raises(ConfigurationError, match="switching"):
        replace(candidate.reward, switching=replace(candidate.reward.switching, measurement_mode="requested"))


def test_reward_breakdown_values_and_total_are_validated(candidate, candidate_transition):
    previous, transition = candidate_transition
    result = CandidateWeightedReward(candidate.reward).calculate_details(previous, transition)
    with pytest.raises(RewardError, match="disagree"):
        replace(result, total=result.total + 1)
    for changes in (dict(raw_value=float("nan")), dict(weight=float("inf")), dict(contribution=float("inf")),
                    dict(enabled=False), dict(unit="")):
        with pytest.raises(RewardError):
            replace(result.components[0], **changes)
