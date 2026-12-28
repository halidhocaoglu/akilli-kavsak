"""Deneyleri çalıştırır, ölçer ve sonuclar/results.csv dosyasına yazar.

Isınma döneminde bütün yöntemlerde aynı Fixed-Time programı çalışır.
Böylece her yöntem ölçüme birebir aynı trafik durumundan başlar.

Çalıştırma (dokuz deneyin hepsi):  python -m simulasyon.run_experiment
Tek deney:  python -m simulasyon.run_experiment --scenario medium --seed 1
"""
import argparse
import csv
import json
import tempfile
from pathlib import Path

from simulasyon.fixed_time import FixedTimeController
from simulasyon.generate_scenarios import DEMAND_FILE
from simulasyon.measurement import read_trips, summarize
from simulasyon.safety import SafetyLayer
from simulasyon.safety_check import check_sequence
from simulasyon.simulation import Simulation

RESULTS_FILE = Path(__file__).resolve().parent.parent / "sonuclar" / "results.csv"


def make_controller(name, flows, turn_ratios):
    if name == "fixed_time":
        return FixedTimeController(flows, turn_ratios)
    raise ValueError(f"Bilinmeyen yöntem: {name}")


CONTROLLERS = ("fixed_time",)


def run(controller, warmup_controller, scenario, seed, warmup_s, end_s):
    """Tek bir deneyi baştan sona çalıştırır, sonuç satırını döndürür."""
    queue_samples = []
    signals = []
    throughput = 0
    with tempfile.TemporaryDirectory() as folder:
        trip_file = Path(folder) / "trips.xml"
        sim = Simulation(scenario, seed, trip_file=trip_file)
        safety = SafetyLayer(sim)
        safety.start()
        try:
            for second in range(1, end_s + 1):
                active = warmup_controller if second <= warmup_s else controller
                if second == warmup_s + 1:  # sayaçlar ölçüm döneminden başlasın
                    changes_before = safety.phase_change_count
                    overrides_before = safety.override_count
                active.act(safety)
                state = safety.step()
                signals.append((state["phase_index"], sim.signal_state()))
                if second > warmup_s:  # ısınma dönemi ölçüme katılmaz
                    queue_samples.append(
                        sum(lane["queue_length"] for lane in state["lanes"].values())
                    )
                    throughput += sim.arrived_count()
            not_entered = sim.pending_count()
            remaining = sim.road_count()
            phase_changes = safety.phase_change_count - changes_before
            overrides = safety.override_count - overrides_before
        finally:
            safety.stop()  # yolculuk dosyası SUMO kapanınca tamamlanır
        trips = read_trips(trip_file, warmup_s, end_s)

    return {
        "controller": controller.name,
        "scenario": scenario,
        "seed": seed,
        **summarize(trips, queue_samples),
        "throughput": throughput,
        "remaining_vehicles": remaining,
        "not_entered_count": not_entered,
        "phase_changes": phase_changes,
        "override_count": overrides,
        "safety_violations": len(check_sequence(signals)),
    }


def main():
    demand = json.loads(DEMAND_FILE.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Kavşak deneylerini çalıştırır.")
    parser.add_argument("--controller", choices=CONTROLLERS)
    parser.add_argument("--scenario", choices=list(demand["scenarios"]))
    parser.add_argument("--seed", type=int, choices=demand["test_seeds"])
    args = parser.parse_args()

    controllers = [args.controller] if args.controller else CONTROLLERS
    scenarios = [args.scenario] if args.scenario else list(demand["scenarios"])
    seeds = [args.seed] if args.seed else demand["test_seeds"]
    warmup_s = demand["warmup_s"]
    end_s = warmup_s + demand["measurement_s"]

    rows = []
    for name in controllers:
        for scenario in scenarios:
            demand_args = (demand["scenarios"][scenario], demand["turn_ratios"])
            for seed in seeds:
                print(f"Çalışıyor: {name}, {scenario}, tohum {seed} ...", flush=True)
                rows.append(run(
                    make_controller(name, *demand_args), FixedTimeController(*demand_args),
                    scenario, seed, warmup_s, end_s,
                ))

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'yöntem':<12}{'senaryo':<8}{'tohum':>6}{'ort.bekleme':>13}{'ort.toplam':>12}"
          f"{'%95':>8}{'ort.kuyruk':>12}{'geçen':>7}{'giremeyen':>11}{'müdahale':>10}{'ihlal':>7}")
    for row in rows:
        print(f"{row['controller']:<12}{row['scenario']:<8}{row['seed']:>6}{row['avg_waiting_time_s']:>13.1f}"
              f"{row['avg_total_waiting_time_s']:>12.1f}{row['p95_total_waiting_time_s']:>8.0f}"
              f"{row['avg_queue_length']:>12.1f}{row['throughput']:>7}{row['not_entered_count']:>11}"
              f"{row['override_count']:>10}{row['safety_violations']:>7}")
    print(f"\nKaydedildi: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
