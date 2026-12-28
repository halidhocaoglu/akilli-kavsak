"""Bir deneyin sonunda performans ölçütlerini hesaplar.

Tanımlar:
  waiting   : aracın yolda durarak geçirdiği toplam süre (hız < 0,1 m/s)
  entry     : yol dolu olduğu için aracın simülasyona geç girme süresi
  total     : waiting + entry. Tıkanan bir yöntemin olduğundan iyi
              görünmemesi için karşılaştırmada buna da bakılmalı.
"""
import math
import xml.etree.ElementTree as ET


def read_trips(trip_file, warmup_s, end_s):
    """Isınma bittikten sonra gelen araçların (waiting, entry) listesini döndürür."""
    trips = []
    for trip in ET.parse(trip_file).getroot().iter("tripinfo"):
        depart = float(trip.get("depart"))
        entry = float(trip.get("departDelay"))
        # Yola hiç giremeyen araçta depart = -1 olur
        planned = depart - entry if depart >= 0 else end_s - entry
        if planned >= warmup_s:
            trips.append((float(trip.get("waitingTime")), entry))
    return trips


def percentile(values, percent):
    """Değerlerin yüzde kaçının altında kaldığı sınır (en yakın sıra yöntemi)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def summarize(trips, queue_samples):
    """Bekleme ve kuyruk ölçümlerini özetler."""
    waiting = [w for w, _ in trips]
    total = [w + e for w, e in trips]
    return {
        "vehicle_count": len(trips),
        "avg_waiting_time_s": round(sum(waiting) / len(waiting), 2),
        "p95_waiting_time_s": round(percentile(waiting, 95), 2),
        "max_waiting_time_s": round(max(waiting), 2),
        "avg_total_waiting_time_s": round(sum(total) / len(total), 2),
        "p95_total_waiting_time_s": round(percentile(total, 95), 2),
        "max_total_waiting_time_s": round(max(total), 2),
        # Sekiz şeritteki toplam kuyruğun zaman ortalaması ve en büyüğü
        "avg_queue_length": round(sum(queue_samples) / len(queue_samples), 2),
        "max_queue_length": max(queue_samples),
    }
