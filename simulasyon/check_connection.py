"""Python - SUMO bağlantısını dener ve ortak durum verisini gösterir.

Çalıştırma:  python -m simulasyon.check_connection
"""
import json

from simulasyon.config import LANE_IDS
from simulasyon.simulation import Simulation

DURATION_S = 300


def main():
    sim = Simulation("medium", seed=1)
    state = sim.start()
    try:
        print("\nBağlantı kuruldu. Her şerit için: araç / kuyruk\n")
        print(f"{'süre':>5} {'faz':>4} {'tür':<8}" + "".join(f"{x:>12}" for x in LANE_IDS))
        for second in range(1, DURATION_S + 1):
            state = sim.step()
            if second % 30 == 0:
                row = f"{second:>5} {state['phase_index']:>4} {state['phase_type']:<8}"
                for values in state["lanes"].values():
                    cell = f"{values['vehicle_count']} / {values['queue_length']}"
                    row += f"{cell:>12}"
                print(row)
    finally:
        sim.stop()

    state["lanes"] = {LANE_IDS[0]: state["lanes"][LANE_IDS[0]]}
    print("\nSon durumun JSON hali (kısa olsun diye tek şerit):")
    print(json.dumps(state, indent=2))
    print("\nBağlantı düzgün kapatıldı.")


if __name__ == "__main__":
    main()
