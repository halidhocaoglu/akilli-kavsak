"""Fixed-Time (sabit süreli) kontrol.

Yeşil süreler Webster yöntemiyle, senaryonun ortalama araç sayılarından
bir kez hesaplanır ve deney boyunca hiç değişmez.

Süreleri görmek için:  python -m simulasyon.fixed_time
"""
import json

from simulasyon.config import (
    ALL_RED_S, GREEN_PHASES, MAX_GREEN_S, MIN_GREEN_S, PHASE_LANES, YELLOW_S,
)
from simulasyon.generate_scenarios import DEMAND_FILE

# İkisi de kendi SUMO kavşağımızda, sürekli kuyruk varken ölçüldü:
SATURATION_FLOW = 1680  # yeşilde bir şeritten geçen araç (saatlik karşılığı)
START_LOSS_S = 0.7      # yeşil yanınca ilk araçların kalkarken kaybettiği süre

# Çok uzun turlar beklemeyi artırdığı için üst sınır
MAX_CYCLE_S = 150


def lane_flow(lane_id, flows, turn_ratios):
    """Bir şeride saatte gelen ortalama araç sayısı."""
    direction, _, lane_number = lane_id.split("_")
    if lane_number == "0":  # sağ şerit: düz + sağa dönüş
        share = turn_ratios["straight"] + turn_ratios["right"]
    else:                   # sol şerit: yalnızca sola dönüş
        share = turn_ratios["left"]
    return flows[direction] * share


def webster_plan(flows, turn_ratios):
    """Her yeşil faz için saniye cinsinden süre döndürür: {0: 22, 3: 5, ...}"""
    # Her fazın yükü: en yoğun şeridinin doluluk oranı
    loads = {
        phase: max(lane_flow(lane, flows, turn_ratios) for lane in lanes) / SATURATION_FLOW
        for phase, lanes in PHASE_LANES.items()
    }
    total_load = sum(loads.values())
    if total_load >= 0.95:
        raise ValueError("Trafik kavşağın kapasitesine çok yakın, Webster yöntemi kullanılamaz.")

    # Bir turda sarı, tüm-kırmızı ve kalkış yüzünden kaybedilen toplam süre
    lost_time = len(GREEN_PHASES) * (YELLOW_S + ALL_RED_S + START_LOSS_S)
    cycle = min((1.5 * lost_time + 5) / (1 - total_load), MAX_CYCLE_S)
    green_total = cycle - lost_time

    # Yeşili yük oranında paylaştır, güvenlik sınırlarının dışına çıkma
    plan = {}
    for phase, load in loads.items():
        green = round(green_total * load / total_load + START_LOSS_S)
        plan[phase] = min(max(green, MIN_GREEN_S[phase]), MAX_GREEN_S[phase])
    return plan


class FixedTimeController:
    name = "fixed_time"

    def __init__(self, flows, turn_ratios):
        self.plan = webster_plan(flows, turn_ratios)

    def act(self, safety):
        """Her saniye çağrılır. Yeşilin süresi dolduysa sıradaki fazı ister."""
        if safety.in_transition or safety.elapsed_s < self.plan[safety.phase]:
            return None
        position = GREEN_PHASES.index(safety.phase)
        return safety.request_phase(GREEN_PHASES[(position + 1) % len(GREEN_PHASES)])


def main():
    demand = json.loads(DEMAND_FILE.read_text(encoding="utf-8"))
    print(f"{'senaryo':<9}{'K-G düz':>8}{'K-G sol':>9}{'D-B düz':>9}{'D-B sol':>9}{'tur':>6}   (saniye)")
    for scenario, flows in demand["scenarios"].items():
        plan = webster_plan(flows, demand["turn_ratios"])
        cycle = sum(plan.values()) + len(plan) * (YELLOW_S + ALL_RED_S)
        print(f"{scenario:<9}{plan[0]:>8}{plan[3]:>9}{plan[6]:>9}{plan[9]:>9}{cycle:>6}")


if __name__ == "__main__":
    main()
