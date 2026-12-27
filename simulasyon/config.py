"""Ekibin ortak kullandığı sabitler: ID'ler, şerit sırası ve ışık fazları.

Bu dosyadaki değerler Oğuz ve Halid'in kodunu da etkiler.
Değiştirmeden önce ekiple konuşulmalı.
"""
from pathlib import Path

SCENARIO_DIR = Path(__file__).resolve().parent / "senaryolar"

SCHEMA_VERSION = "1.0"
TRAFFIC_LIGHT_ID = "center"

# Ortak şerit sırası. _0 = düz + sağa dönüş, _1 = yalnızca sola dönüş
LANE_IDS = (
    "north_in_0", "north_in_1",
    "east_in_0", "east_in_1",
    "south_in_0", "south_in_1",
    "west_in_0", "west_in_1",
)

# DQN eylemi -> yeşil faz numarası
ACTION_TO_PHASE = {0: 0, 1: 3, 2: 6, 3: 9}
GREEN_PHASES = tuple(ACTION_TO_PHASE.values())


def phase_type(phase_index):
    """Fazlar üçerli gruplar halindedir: yeşil, sarı, tüm-kırmızı."""
    return ("green", "yellow", "all_red")[phase_index % 3]
