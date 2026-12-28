"""SUMO simülasyonunu Python'dan yöneten sınıf (TraCI).

Kullanım:
    sim = Simulation("medium", seed=1)
    sim.start()
    state = sim.step()   # 1 saniye ilerletir, ortak formatta durum döndürür
    sim.stop()
"""
import itertools

import traci
from traci.exceptions import FatalTraCIError

from simulasyon.config import (
    LANE_IDS, SCENARIO_DIR, SCHEMA_VERSION, TRAFFIC_LIGHT_ID, phase_type,
)

# Her bağlantıya ayrı bir ad verir; eski bir bağlantıyla karışmaz
_connection_numbers = itertools.count(1)


class Simulation:
    def __init__(self, scenario, seed, gui=False, trip_file=None):
        """trip_file verilirse SUMO, kapanırken her aracın yolculuk kaydını oraya yazar."""
        self.config_file = SCENARIO_DIR / f"{scenario}_s{seed}.sumocfg"
        self.gui = gui
        self.trip_file = trip_file
        self.connection = None

    def start(self):
        """SUMO'yu başlatır ve ilk durumu döndürür."""
        if self.connection is not None:
            raise RuntimeError("Simülasyon zaten çalışıyor.")
        if not self.config_file.exists():
            raise FileNotFoundError(
                f"{self.config_file.name} yok. Önce şunu çalıştır: "
                "python -m simulasyon.generate_scenarios"
            )
        program = "sumo-gui" if self.gui else "sumo"
        label = f"sim_{next(_connection_numbers)}"
        command = [program, "-c", str(self.config_file), "--no-step-log"]
        if self.trip_file is not None:
            command += [
                "--tripinfo-output", str(self.trip_file),
                # Yolculuğu bitmeyen ve yola hiç giremeyen araçlar da yazılsın
                "--tripinfo-output.write-unfinished",
                "--tripinfo-output.write-undeparted",
            ]
        traci.start(command, label=label)
        self.connection = traci.getConnection(label)
        try:
            return self.get_state()
        except BaseException:
            self.stop()  # yarım kalan başlatmada SUMO açık kalmasın
            raise

    def step(self):
        """Simülasyonu 1 saniye ilerletir ve yeni durumu döndürür."""
        self._check_running()
        self.connection.simulationStep()
        return self.get_state()

    def stop(self):
        """SUMO'yu kapatır. Zaten kapalıysa veya çökmüşse sorun çıkarmaz."""
        connection, self.connection = self.connection, None
        if connection is not None:
            try:
                connection.close()
            except (FatalTraCIError, OSError):
                pass  # SUMO beklenmedik şekilde kapanmış, kapatılacak bağlantı yok

    def reset(self):
        """Aynı senaryoyu 0. saniyeden yeniden başlatır."""
        self.stop()
        return self.start()

    def get_state(self):
        """Ekibin ortak JSON formatında anlık durum."""
        self._check_running()
        light = self.connection.trafficlight
        lane = self.connection.lane
        phase_index = light.getPhase(TRAFFIC_LIGHT_ID)
        return {
            "schema_version": SCHEMA_VERSION,
            "sim_time_s": self.connection.simulation.getTime(),
            "traffic_light_id": TRAFFIC_LIGHT_ID,
            "phase_index": phase_index,
            "phase_type": phase_type(phase_index),
            "phase_elapsed_s": light.getSpentDuration(TRAFFIC_LIGHT_ID),
            "lanes": {
                lane_id: {
                    "vehicle_count": lane.getLastStepVehicleNumber(lane_id),
                    # Duran araç sayısı (hız < 0,1 m/s)
                    "queue_length": lane.getLastStepHaltingNumber(lane_id),
                    # Şeritteki araçların o anki bekleme sürelerinin toplamı
                    "waiting_time_s": lane.getWaitingTime(lane_id),
                }
                for lane_id in LANE_IDS
            },
        }

    def set_phase(self, phase_index):
        """Işığı verilen faza geçirir ve değiştirilene kadar orada tutar.

        DİKKAT: Hiçbir güvenlik kontrolü yapmaz. Yalnızca SafetyLayer kullanmalı.
        """
        self._check_running()
        light = self.connection.trafficlight
        light.setPhase(TRAFFIC_LIGHT_ID, phase_index)
        light.setPhaseDuration(TRAFFIC_LIGHT_ID, 1_000_000)

    def arrived_count(self):
        """Son saniyede yolculuğunu tamamlayan araç sayısı."""
        self._check_running()
        return self.connection.simulation.getArrivedNumber()

    def road_count(self):
        """Şu anda yolda olan araç sayısı."""
        self._check_running()
        return self.connection.vehicle.getIDCount()

    def signal_state(self):
        """12 hareketin gerçekten yanan ışıkları, örneğin 'GGrrrrGGrrrr'."""
        self._check_running()
        return self.connection.trafficlight.getRedYellowGreenState(TRAFFIC_LIGHT_ID)

    def pending_count(self):
        """Yol dolu olduğu için henüz simülasyona giremeyen araç sayısı."""
        self._check_running()
        return len(self.connection.simulation.getPendingVehicles())

    def _check_running(self):
        if self.connection is None:
            raise RuntimeError("Simülasyon çalışmıyor. Önce start() çağrılmalı.")
