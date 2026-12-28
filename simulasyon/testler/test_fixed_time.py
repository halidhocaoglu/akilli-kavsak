"""Fixed-Time denetleyicisinin testleri."""
import json
from itertools import groupby

import pytest

from simulasyon.config import GREEN_PHASES, MAX_GREEN_S, MIN_GREEN_S
from simulasyon.fixed_time import FixedTimeController, webster_plan
from simulasyon.generate_scenarios import DEMAND_FILE
from simulasyon.safety import SafetyLayer
from simulasyon.simulation import Simulation

DEMAND = json.loads(DEMAND_FILE.read_text(encoding="utf-8"))
TURNS = DEMAND["turn_ratios"]


def test_plan_matches_hand_calculation():
    # medium: en yoğun şeritlerde 400, 100, 280, 70 araç/saat -> toplam yük 850/1680 = 0,506
    # kayıp = 4 * (3 + 2 + 0,7) = 22,8 sn, tur = (1,5 * 22,8 + 5) / (1 - 0,506) = 79,3 sn
    # K-G düz = (79,3 - 22,8) * 400/850 + 0,7 = 27 sn
    assert webster_plan(DEMAND["scenarios"]["medium"], TURNS) == {0: 27, 3: 7, 6: 19, 9: 5}


@pytest.mark.parametrize("scenario", list(DEMAND["scenarios"]))
def test_plan_respects_limits(scenario):
    for phase, green in webster_plan(DEMAND["scenarios"][scenario], TURNS).items():
        assert MIN_GREEN_S[phase] <= green <= MAX_GREEN_S[phase]


def test_overload_is_reported():
    with pytest.raises(ValueError):
        webster_plan({"north": 1500, "south": 1500, "east": 1500, "west": 1500}, TURNS)


@pytest.mark.parametrize("scenario", list(DEMAND["scenarios"]))
def test_simulation_follows_plan(scenario):
    """SUMO'da yanan yeşiller plandaki sıra ve sürelerle birebir aynı olmalı."""
    controller = FixedTimeController(DEMAND["scenarios"][scenario], TURNS)
    safety = SafetyLayer(Simulation(scenario, seed=1))
    safety.start()
    phases, statuses = [], set()
    try:
        for _ in range(600):
            result = controller.act(safety)
            if result is not None:
                statuses.add(result.status)
            phases.append(safety.step()["phase_index"])
    finally:
        safety.stop()
    greens = [(p, len(list(g))) for p, g in groupby(phases) if p in GREEN_PHASES][:-1]
    assert statuses == {"applied"}  # güvenlik katmanı hiç müdahale etmedi
    for number, (phase, duration) in enumerate(greens):
        assert phase == GREEN_PHASES[number % 4]
        assert duration == controller.plan[phase]
