"""demand.json içindeki araç sayılarından SUMO trafik senaryoları üretir.

Her senaryo ve tohum için simulasyon/senaryolar/ klasörüne iki dosya yazar:
  <senaryo>_s<tohum>.rou.xml  : hangi araç, ne zaman, nereden nereye
  <senaryo>_s<tohum>.sumocfg  : SUMO'nun açacağı ayar dosyası

Aynı tohum her zaman aynı araçları üretir. Böylece bütün kontrol
yöntemleri birebir aynı trafikle karşılaştırılır.

Çalıştırma:  python -m simulasyon.generate_scenarios
Başka tohumlar için:  python -m simulasyon.generate_scenarios --seeds 100-109 200-204
"""
import argparse
import json
import random
from pathlib import Path

from simulasyon.config import SCENARIO_DIR

DEMAND_FILE = Path(__file__).resolve().parent / "demand.json"

# Her yönden gelen aracın sağa, düz ve sola gittiğinde çıktığı kol
DESTINATIONS = {
    "north": {"right": "west", "straight": "south", "left": "east"},
    "east": {"right": "north", "straight": "west", "left": "south"},
    "south": {"right": "east", "straight": "north", "left": "west"},
    "west": {"right": "south", "straight": "east", "left": "north"},
}


def generate_vehicles(scenario, seed, flows, turn_ratios, end_s):
    """(kalkış zamanı, giriş kolu, çıkış kolu) listesini zamana göre sıralı döndürür."""
    vehicles = []
    for origin, vehicles_per_hour in flows.items():
        rng = random.Random(f"{scenario}-{origin}-{seed}")
        depart = 0.0
        while True:
            # Araçlar eşit değil, rastgele aralıklarla gelir.
            # Ortalama aralık = 3600 / saatlik araç sayısı
            depart += rng.expovariate(vehicles_per_hour / 3600)
            if depart >= end_s:
                break
            turn = rng.choices(list(turn_ratios), weights=list(turn_ratios.values()))[0]
            vehicles.append((depart, origin, DESTINATIONS[origin][turn]))
    return sorted(vehicles)


def write_routes(path, vehicles):
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<routes>",
        '    <vType id="car" vClass="passenger"/>',
    ]
    for number, (depart, origin, destination) in enumerate(vehicles):
        lines.append(
            f'    <vehicle id="{origin}_{number}" type="car" depart="{depart:.2f}" '
            f'departLane="best" departSpeed="max">'
            f'<route edges="{origin}_in {destination}_out"/></vehicle>'
        )
    lines.append("</routes>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sumo_config(path, route_file, seed, end_s):
    path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="../ag/intersection.net.xml"/>
        <route-files value="{route_file}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{end_s}"/>
    </time>
    <processing>
        <!-- Çok bekleyen aracı SUMO'nun ışınlamasını kapatır; yoksa bekleme süreleri yanlış çıkar -->
        <time-to-teleport value="-1"/>
    </processing>
    <random_number>
        <seed value="{seed}"/>
    </random_number>
</configuration>
""",
        encoding="utf-8",
    )


def parse_seeds(text):
    """'5' -> [5], '100-103' -> [100, 101, 102, 103]"""
    first, _, last = text.partition("-")
    seeds = list(range(int(first), int(last or first) + 1))
    if not seeds:
        raise argparse.ArgumentTypeError(f"Geçersiz tohum aralığı: {text}")
    return seeds


def main():
    demand = json.loads(DEMAND_FILE.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Trafik senaryoları üretir.")
    parser.add_argument("--seeds", type=parse_seeds, nargs="+", default=[demand["test_seeds"]])
    seeds = [seed for group in parser.parse_args().seeds for seed in group]
    end_s = demand["warmup_s"] + demand["measurement_s"]
    SCENARIO_DIR.mkdir(exist_ok=True)

    for scenario, flows in demand["scenarios"].items():
        for seed in seeds:
            name = f"{scenario}_s{seed}"
            vehicles = generate_vehicles(scenario, seed, flows, demand["turn_ratios"], end_s)
            write_routes(SCENARIO_DIR / f"{name}.rou.xml", vehicles)
            write_sumo_config(SCENARIO_DIR / f"{name}.sumocfg", f"{name}.rou.xml", seed, end_s)
            print(f"{name:<10} {len(vehicles):>5} araç")


if __name__ == "__main__":
    main()
