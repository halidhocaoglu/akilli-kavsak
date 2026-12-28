"""Yanan ışıkları güvenlik katmanından bağımsız olarak denetler.

Güvenlik katmanı kendi kendini onaylamasın diye SUMO'da gerçekten yanan
ışıklara bakar. Deneylerde ve testlerde kullanılır.
"""
from itertools import groupby
from pathlib import Path

import sumolib

from simulasyon.config import (
    ALL_RED_S, GREEN_PHASES, MAX_GREEN_S, MIN_GREEN_S, TRAFFIC_LIGHT_ID, YELLOW_S,
)

NET_FILE = Path(__file__).resolve().parent / "ag" / "intersection.net.xml"


def conflicting_pairs():
    """Kavşak dosyasına göre yolları kesişen hareket çiftleri."""
    net = sumolib.net.readNet(str(NET_FILE))
    node = net.getNode(TRAFFIC_LIGHT_ID)
    link_of = {}
    for from_lane, to_lane, light_index in net.getTrafficLights()[0].getConnections():
        for connection in from_lane.getOutgoing():
            if connection.getToLane() == to_lane:
                link_of[light_index] = node.getLinkIndex(connection)
    return [
        (a, b) for a in link_of for b in link_of
        if a < b and (node.areFoes(link_of[a], link_of[b]) or node.areFoes(link_of[b], link_of[a]))
    ]


def check_sequence(records):
    """Saniye saniye kaydedilen ışıkları denetler, bulduğu ihlalleri döndürür."""
    problems = []
    pairs = conflicting_pairs()
    for signal in {signal for _, signal in records}:
        for a, b in pairs:
            if signal[a] in "Gy" and signal[b] in "Gy":
                problems.append(f"çakışma {a}-{b}")

    blocks = [(phase, len(list(group))) for phase, group in groupby(p for p, _ in records)]
    for number, (phase, duration) in enumerate(blocks):
        last = number == len(blocks) - 1  # son blok yarım kalmış olabilir
        kind = phase % 3
        if kind == 0:
            if duration > MAX_GREEN_S[phase]:
                problems.append(f"uzun yeşil {phase}: {duration}")
            if not last and duration < MIN_GREEN_S[phase]:
                problems.append(f"kısa yeşil {phase}: {duration}")
        elif not last and duration != (YELLOW_S if kind == 1 else ALL_RED_S):
            problems.append(f"yanlış geçiş süresi {phase}: {duration}")
        if not last:
            following = blocks[number + 1][0]
            if following != phase + 1 if kind < 2 else following not in GREEN_PHASES:
                problems.append(f"yanlış sıra {phase} -> {following}")
    return problems
