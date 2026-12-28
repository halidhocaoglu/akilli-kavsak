"""Güvenlik katmanı testleri.

Çalıştırma:  python -m pytest simulasyon/testler
"""
import random

import pytest

from simulasyon.config import (
    ACTION_TO_PHASE, ALL_RED_S, GREEN_PHASES, MAX_GREEN_S, MAX_RED_S,
    MIN_GREEN_S, YELLOW_S,
)
from simulasyon.safety import SafetyError, SafetyLayer
from simulasyon.safety_check import check_sequence, conflicting_pairs
from simulasyon.simulation import Simulation


@pytest.fixture
def safety():
    layer = SafetyLayer(Simulation("medium", seed=1))
    layer.start()
    yield layer
    layer.stop()


def run_steps(layer, count):
    for _ in range(count):
        layer.step()


def test_conflicts_are_known():
    # Denetimin boşa çalışmadığını gösterir: kesişen hareketler gerçekten bulunuyor
    assert len(conflicting_pairs()) > 0


@pytest.mark.parametrize("scenario", ["low", "medium", "high"])
def test_random_requests_never_break_rules(scenario):
    """Rastgele, kötü davranan bir algoritma bile kuralları bozamamalı."""
    rng = random.Random(42)
    layer = SafetyLayer(Simulation(scenario, seed=1))
    layer.start()
    records = []
    try:
        for _ in range(1500):
            if rng.random() < 0.3:
                layer.request_phase(rng.choice(GREEN_PHASES))
            state = layer.step()
            records.append((state["phase_index"], layer.simulation.signal_state()))
    finally:
        layer.stop()
    assert check_sequence(records) == []


def test_checker_detects_violations():
    """Denetleyicinin kendisi hatalı sıraları yakalayabiliyor mu?"""
    green, yellow, red = "GGrrrrGGrrrr", "yyrrrryyrrrr", "r" * 12
    skipped_yellow = [(0, green)] * 15 + [(6, "rrrGGrrrrGGr")] * 15
    short_yellow = [(0, green)] * 15 + [(1, yellow)] * 1 + [(2, red)] * 2 + [(3, red)]
    short_green = [(0, green)] * 4 + [(1, yellow)] * 3 + [(2, red)]
    conflict = [(0, "GGrGGrGGrGGr")] * 12
    for records in (skipped_yellow, short_yellow, short_green, conflict):
        assert check_sequence(records) != []


def test_invalid_phase_raises(safety):
    for phase in (1, 2, 12, -1):
        with pytest.raises(ValueError):
            safety.request_phase(phase)


def test_minimum_green(safety):
    run_steps(safety, MIN_GREEN_S[0] - 1)
    assert safety.valid_actions() == (0,)
    result = safety.request_phase(6)
    assert (result.status, result.reason) == ("rejected", "min_green")
    safety.step()
    assert safety.request_phase(6).status == "applied"


def test_transition_order_and_rejection(safety):
    run_steps(safety, 15)
    safety.request_phase(6)
    seen = []
    for _ in range(YELLOW_S + ALL_RED_S):
        seen.append(safety.step()["phase_index"])
        result = safety.request_phase(9)
        assert (result.status, result.reason, result.target_phase) == ("rejected", "in_transition", 6)
        assert safety.valid_actions() == ()
    assert seen == [1] * YELLOW_S + [2] * ALL_RED_S
    assert safety.step()["phase_index"] == 6


def test_same_phase_keeps_green(safety):
    run_steps(safety, 20)
    result = safety.request_phase(0)
    assert (result.status, result.reason) == ("applied", "already_active")
    assert safety.step()["phase_index"] == 0


def test_maximum_green(safety):
    run_steps(safety, MAX_GREEN_S[0])
    assert safety.state["phase_index"] == 0
    assert 0 not in safety.valid_actions()
    result = safety.request_phase(0)
    assert (result.status, result.reason) == ("overridden", "max_green")
    assert safety.step()["phase_index"] == 1


def test_maximum_green_without_any_request(safety):
    run_steps(safety, MAX_GREEN_S[0] + 1)
    assert safety.state["phase_index"] == 1


def test_waiting_direction_is_not_starved(safety):
    """Algoritma yalnızca iki faz arasında gidip gelse de diğerleri yeşil almalı."""
    served, longest_red = set(), 0
    for second in range(1200):
        if second % 15 == 0:
            safety.request_phase(6 if safety.phase == 0 else 0)
        served.add(safety.step()["phase_index"])
        waiting = [red for phase, red in safety.red_s.items() if safety._queue(phase) > 0]
        longest_red = max([longest_red, *waiting])
    assert set(GREEN_PHASES) <= served
    # Sınır dolduğunda en fazla iki açlık geçişi daha araya girebilir
    assert longest_red <= MAX_RED_S + 60, longest_red


def test_valid_actions_are_applied_exactly(safety):
    rng = random.Random(7)
    for _ in range(800):
        actions = safety.valid_actions()
        if actions:
            assert safety.request_phase(ACTION_TO_PHASE[rng.choice(actions)]).status == "applied"
        safety.step()


def test_outside_interference_is_detected(safety):
    safety.step()
    safety.simulation.set_phase(6)  # güvenlik katmanını atlayan bir müdahale
    with pytest.raises(SafetyError):
        safety.step()


def test_reset_restarts_everything(safety):
    first = safety.reset()
    run_steps(safety, 100)
    assert safety.reset() == first
    assert (safety.phase, safety.elapsed_s) == (0, 0)


def test_override_during_steps_is_reported(safety):
    """İstekten sonra, saniyeler ilerlerken yapılan müdahale de görünmeli."""
    run_steps(safety, MAX_GREEN_S[0] - 2)
    assert safety.request_phase(0).status == "applied"
    assert safety.override_count == 0
    run_steps(safety, 3)
    assert safety.override_count == 1
    override = safety.last_override
    assert (override.status, override.reason) == ("overridden", "max_green")
    assert override.requested_phase == 0
    assert override.target_phase == safety.target_phase != 0


def test_longest_waiting_direction_goes_first(safety):
    """Birden fazla yön sınırı aşarsa en uzun süredir bekleyen önce geçmeli."""
    run_steps(safety, 30)
    for lane in safety.state["lanes"].values():
        lane["queue_length"] = 1
    safety.red_s.update({3: MAX_RED_S + 5, 6: MAX_RED_S + 20, 9: MAX_RED_S})
    assert safety.valid_actions() == (2,)
    result = safety.request_phase(3)
    assert (result.status, result.reason) == ("overridden", "max_red")
    assert (result.requested_phase, result.target_phase) == (3, 6)


def test_lost_connection_can_be_closed_and_restarted():
    layer = SafetyLayer(Simulation("low", seed=1))
    layer.start()
    layer.simulation.connection._socket.close()  # bağlantı aniden koptu
    with pytest.raises(Exception):
        run_steps(layer, 5)
    layer.stop()
    layer.stop()  # ikinci kez kapatmak da sorun çıkarmamalı
    assert layer.start()["sim_time_s"] == 0
    layer.stop()
