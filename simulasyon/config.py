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


# --- Güvenlik katmanı ayarları (saniye). Süreler ekip onayı bekliyor. ---

# Yeşil faz -> o fazda geçen şeritler
PHASE_LANES = {
    0: ("north_in_0", "south_in_0"),  # kuzey-güney düz + sağ
    3: ("north_in_1", "south_in_1"),  # kuzey-güney sol
    6: ("east_in_0", "west_in_0"),    # doğu-batı düz + sağ
    9: ("east_in_1", "west_in_1"),    # doğu-batı sol
}
MIN_GREEN_S = {0: 10, 3: 5, 6: 10, 9: 5}
MAX_GREEN_S = {0: 60, 3: 30, 6: 60, 9: 30}
YELLOW_S = 3
ALL_RED_S = 2
# Kuyruğu olan bir yön bu süre kırmızıda kalırsa sıradaki yeşil ona verilir
MAX_RED_S = 180
