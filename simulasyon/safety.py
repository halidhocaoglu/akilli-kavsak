"""Güvenlik katmanı: ışığı değiştirebilen tek yer.

Fixed-Time, Rule-Based ve DQN ışığa doğrudan dokunmaz, buradan faz ister.
Katman her değişimde şunları uygular:
  yeşil -> 3 sn sarı -> 2 sn tüm-kırmızı -> yeni yeşil

Kurallar:
  - Minimum yeşil dolmadan faz değişmez.
  - Maksimum yeşil dolunca faz zorunlu olarak değişir.
  - Kuyruğu olan bir yön MAX_RED_S süresince kırmızıda kalırsa sıradaki yeşil onundur.
    (Süren geçiş ve minimum yeşil önce tamamlanır, bu yüzden sınır biraz aşılabilir.)
  - Geçiş sürerken yeni istek kabul edilmez.

Kullanım:
    safety = SafetyLayer(Simulation("medium", seed=1))
    state = safety.start()
    result = safety.request_phase(6)
    state = safety.step()
    safety.stop()
"""
from dataclasses import dataclass

from simulasyon.config import (
    ACTION_TO_PHASE, ALL_RED_S, GREEN_PHASES, MAX_GREEN_S, MAX_RED_S,
    MIN_GREEN_S, PHASE_LANES, YELLOW_S, phase_type,
)


class SafetyError(RuntimeError):
    """Işık, güvenlik katmanının beklediğinden farklı bir fazda."""


@dataclass(frozen=True)
class PhaseResult:
    status: str            # "applied", "rejected" veya "overridden"
    reason: str
    requested_phase: int | None  # hiç istek yapılmadıysa None
    target_phase: int      # yanan ya da geçilmekte olan yeşil faz


class SafetyLayer:
    def __init__(self, simulation):
        self.simulation = simulation

    # --- Simülasyon yönetimi ---

    def start(self):
        self.simulation.start()
        return self._take_control()

    def reset(self):
        self.simulation.reset()
        return self._take_control()

    def stop(self):
        self.simulation.stop()

    def step(self):
        """Gerekli ışık geçişini yapar, sonra simülasyonu 1 saniye ilerletir."""
        self._update_light()
        self.state = self.simulation.step()
        self.elapsed_s += 1
        for phase in GREEN_PHASES:
            self.red_s[phase] = 0 if phase == self.phase else self.red_s[phase] + 1
        if self.state["phase_index"] != self.phase:
            raise SafetyError(
                f"Beklenen faz {self.phase}, yanan faz {self.state['phase_index']}. "
                "Işık güvenlik katmanı dışından değiştirilmiş."
            )
        return self.state

    # --- Algoritmaların kullandığı kısım ---

    @property
    def in_transition(self):
        """Sarı veya tüm-kırmızı sürüyorsa True."""
        return phase_type(self.phase) != "green"

    def request_phase(self, phase_index):
        """Bir yeşil faz ister. Sonucu PhaseResult olarak döndürür."""
        if phase_index not in GREEN_PHASES:
            raise ValueError(f"Geçersiz faz: {phase_index}. Geçerli fazlar: {GREEN_PHASES}")
        self.requested_phase = phase_index

        if self.in_transition:
            return PhaseResult("rejected", "in_transition", phase_index, self.target_phase)

        forced = self._forced_phase()
        if forced is not None and phase_index != forced:
            # Maksimum yeşilde algoritma başka bir faz seçtiyse seçimine uyulur
            if self._starving_phase() is None and phase_index != self.phase:
                forced = phase_index
            else:
                return self._override(forced)

        if phase_index == self.phase:
            return PhaseResult("applied", "already_active", phase_index, self.phase)
        if self.elapsed_s < MIN_GREEN_S[self.phase]:
            return PhaseResult("rejected", "min_green", phase_index, self.phase)

        self._begin_transition(phase_index)
        return PhaseResult("applied", "transition_started", phase_index, phase_index)

    def valid_actions(self):
        """Şu an istenirse aynen uygulanacak DQN eylemleri."""
        if self.in_transition:
            phases = ()
        elif self.elapsed_s < MIN_GREEN_S[self.phase]:
            phases = (self.phase,)
        elif self._starving_phase() is not None:
            phases = (self._starving_phase(),)
        elif self.elapsed_s >= MAX_GREEN_S[self.phase]:
            phases = tuple(p for p in GREEN_PHASES if p != self.phase)
        else:
            phases = GREEN_PHASES
        return tuple(a for a, phase in ACTION_TO_PHASE.items() if phase in phases)

    # --- İç işleyiş ---

    def _take_control(self):
        """Işığı ilk yeşil fazdan başlatır ve bütün sayaçları sıfırlar."""
        self.phase = GREEN_PHASES[0]
        self.target_phase = self.phase
        self.elapsed_s = 0
        self.red_s = {phase: 0 for phase in GREEN_PHASES}
        self.requested_phase = None   # algoritmanın son isteği
        self.last_override = None     # güvenlik katmanının son müdahalesi (PhaseResult)
        self.override_count = 0
        self.phase_change_count = 0   # başlatılan yeşil faz değişimi sayısı
        self.simulation.set_phase(self.phase)
        self.state = self.simulation.get_state()
        return self.state

    def _set_phase(self, phase_index):
        self.simulation.set_phase(phase_index)
        self.phase = phase_index
        self.elapsed_s = 0

    def _begin_transition(self, target_phase):
        """Yeşili bitirip sarıyı başlatır. Sarı her zaman yeşilin bir sonrasındadır."""
        self.target_phase = target_phase
        self.phase_change_count += 1
        self._set_phase(self.phase + 1)

    def _override(self, forced):
        """Algoritmanın isteğinden bağımsız olarak zorunlu fazı uygular ve kaydeder."""
        reason = "max_red" if self._starving_phase() is not None else "max_green"
        self.last_override = PhaseResult("overridden", reason, self.requested_phase, forced)
        self.override_count += 1
        self._begin_transition(forced)
        return self.last_override

    def _update_light(self):
        kind = phase_type(self.phase)
        if kind == "yellow" and self.elapsed_s >= YELLOW_S:
            self._set_phase(self.phase + 1)
        elif kind == "all_red" and self.elapsed_s >= ALL_RED_S:
            self._set_phase(self.target_phase)
        elif kind == "green":
            forced = self._forced_phase()
            if forced is not None:
                # İstek anında değil, saniyeler ilerlerken yapılan müdahale.
                # Algoritma bunu override_count ve last_override ile görür.
                self._override(forced)

    def _queue(self, phase):
        return sum(self.state["lanes"][lane]["queue_length"] for lane in PHASE_LANES[phase])

    def _starving_phase(self):
        """Kuyruğu olup çok uzun süredir kırmızıda kalan faz, yoksa None."""
        waiting = [
            phase for phase in GREEN_PHASES
            if phase != self.phase and self.red_s[phase] >= MAX_RED_S and self._queue(phase) > 0
        ]
        return max(waiting, key=self.red_s.get) if waiting else None

    def _forced_phase(self):
        """Faz zorunlu değişmeliyse geçilecek fazı, değilse None döndürür."""
        if self.elapsed_s < MIN_GREEN_S[self.phase]:
            return None
        starving = self._starving_phase()
        if starving is not None:
            return starving
        if self.elapsed_s >= MAX_GREEN_S[self.phase]:
            others = [phase for phase in GREEN_PHASES if phase != self.phase]
            # Önce kuyruğu olanlar, aralarında en uzun süredir bekleyen
            return max(others, key=lambda p: (self._queue(p) > 0, self.red_s[p]))
        return None
