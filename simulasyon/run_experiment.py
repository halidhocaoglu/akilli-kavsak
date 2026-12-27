"""Deneyleri çalıştırır, ölçer ve sonuclar/results.csv dosyasına yazar.

Çalıştırma (dokuz deneyin hepsi):  python -m simulasyon.run_experiment
Tek deney:  python -m simulasyon.run_experiment --scenario medium --seed 1
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from simulasyon.generate_scenarios import DEMAND_FILE
from simulasyon.measurement import read_trips, summarize
from simulasyon.simulation import Simulation

RESULTS_FILE = Path(__file__).resolve().parent.parent / "sonuclar" / "results.csv"


def run(scenario, seed, warmup_s, end_s):
    """Tek bir deneyi baştan sona çalıştırır, sonuç satırını döndürür."""
    queue_samples = []
    throughput = 0
    with tempfile.TemporaryDirectory() as folder:
        trip_file = Path(folder) / "trips.xml"
        sim = Simulation(scenario, seed, trip_file=trip_file)
        sim.start()
        try:
            for second in range(1, end_s + 1):
                state = sim.step()
                if second > warmup_s:  # ısınma dönemi ölçüme katılmaz
                    queue_samples.append(
                        sum(lane["queue_length"] for lane in state["lanes"].values())
                    )
                    throughput += sim.arrived_count()
            not_entered = sim.pending_count()
        finally:
            sim.stop()  # yolculuk dosyası SUMO kapanınca tamamlanır
        trips = read_trips(trip_file, warmup_s, end_s)

    return {
        # Şimdilik kavşak dosyasındaki geçici sabit süreler kullanılıyor
        "controller": "temporary_static",
        "scenario": scenario,
        "seed": seed,
        **summarize(trips, queue_samples, throughput, not_entered),
    }


def main():
    demand = json.loads(DEMAND_FILE.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Kavşak deneylerini çalıştırır.")
    parser.add_argument("--scenario", choices=list(demand["scenarios"]))
    parser.add_argument("--seed", type=int, choices=demand["test_seeds"])
    args = parser.parse_args()

    scenarios = [args.scenario] if args.scenario else list(demand["scenarios"])
    seeds = [args.seed] if args.seed else demand["test_seeds"]
    warmup_s = demand["warmup_s"]
    end_s = warmup_s + demand["measurement_s"]

    rows = []
    for scenario in scenarios:
        for seed in seeds:
            print(f"Çalışıyor: {scenario}, tohum {seed} ...", flush=True)
            rows.append(run(scenario, seed, warmup_s, end_s))

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'senaryo':<8}{'tohum':>6}{'ort.bekleme':>13}{'ort.toplam':>12}"
          f"{'%95':>8}{'ort.kuyruk':>12}{'geçen':>7}{'giremeyen':>11}")
    for row in rows:
        print(f"{row['scenario']:<8}{row['seed']:>6}{row['avg_waiting_time_s']:>13.1f}"
              f"{row['avg_total_waiting_time_s']:>12.1f}{row['p95_total_waiting_time_s']:>8.0f}"
              f"{row['avg_queue_length']:>12.1f}{row['throughput']:>7}{row['not_entered_count']:>11}")
    print(f"\nKaydedildi: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
