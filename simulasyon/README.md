# Simülasyon modülü

Tek, dört kollu kavşağın SUMO simülasyonu, TraCI bağlantısı ve ölçüm sistemi.
Sorumlu: Meryem Şen

## Kurulum

Komutlar deponun ana klasöründe çalıştırılır. Dört SUMO paketi de 1.29.0 olmalıdır.
Mac'te `sumo-gui` için ayrıca XQuartz gerekir.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r simulasyon/requirements.txt
```

## Çalıştırma

```bash
netconvert -c simulasyon/ag/intersection.netccfg   # kavşak ağını üretir
python -m simulasyon.generate_scenarios            # dokuz senaryoyu üretir
python -m simulasyon.check_connection              # TraCI bağlantısını dener
python -m simulasyon.fixed_time                    # Fixed-Time sürelerini gösterir
python -m simulasyon.run_experiment                # deneyleri ölçer, CSV yazar
python -m pip install -r simulasyon/requirements-test.txt
python -m pytest simulasyon/testler                # güvenlik testleri
sumo-gui -c simulasyon/senaryolar/medium_s1.sumocfg --delay 300   # izlemek için
```

## Dosyalar

| Dosya | Görevi |
|---|---|
| `config.py` | Ortak ID'ler, şerit sırası, eylem-faz eşleşmesi |
| `demand.json` | Araç sayıları, dönüş oranları, süreler, tohumlar |
| `generate_scenarios.py` | Trafik senaryolarını üretir |
| `simulation.py` | `start`, `step`, `reset`, `stop` ve ortak durum verisi |
| `safety.py` | Güvenlik katmanı: `request_phase`, `valid_actions` |
| `fixed_time.py` | Fixed-Time kontrol, süreler Webster yöntemiyle |
| `safety_check.py` | Yanan ışıkları bağımsız denetler |
| `testler/` | Otomatik testler |
| `measurement.py` | Performans ölçütleri |
| `run_experiment.py` | Deneyleri çalıştırır, `sonuclar/results.csv` yazar |
| `ag/` | Kavşak ve trafik ışığı tanımı |
| `senaryolar/` | Üretilen senaryolar |

## Python'dan kullanım

```python
from simulasyon.simulation import Simulation

sim = Simulation("medium", seed=1)
state = sim.start()
state = sim.step()   # 1 saniye ilerler
sim.stop()
```

## Güvenlik katmanı

Algoritmalar ışığa doğrudan dokunmaz, `SafetyLayer` üzerinden faz ister.
Süreler `config.py` içindedir ve ekip onayı bekler.

| `status` | `reason` | Anlamı |
|---|---|---|
| applied | transition_started | Geçiş başladı |
| applied | already_active | Aynı faz zaten yeşil, sürüyor |
| rejected | min_green | Minimum yeşil dolmadı |
| rejected | in_transition | Sarı veya tüm-kırmızı sürüyor |
| overridden | max_green | Maksimum yeşil doldu, başka faza geçildi |
| overridden | max_red | Çok uzun bekleyen yöne geçildi |

0, 3, 6, 9 dışındaki faz istekleri `ValueError` verir. Reddedilen istek saklanmaz.
Müdahale istek anında değil, saniyeler ilerlerken de olabilir. Bu yüzden adım sonunda
`override_count` ve `last_override` (istenen faz, uygulanan faz, sebep) da kontrol edilmelidir.
`valid_actions()` o an aynen uygulanacak DQN eylemlerini döndürür.

## Bilinmesi gerekenler

- Araç sayıları gerçek veri değil, varsayımdır.
- 1, 2 ve 3 tohumları yalnızca nihai testler içindir.
- `waiting_time_s` anlık değerdir, birikimli sayaç değildir.
- Fixed-Time süreleri her senaryo için ayrı hesaplanır. Doygun akış (1680 araç/saat) ve kalkış kaybı (0,7 sn) kendi SUMO kavşağımızda ölçülmüştür.
- Isınma döneminde (ilk 300 sn) bütün yöntemlerde aynı Fixed-Time programı çalışır.
- Eğitim ve doğrulama tohumları: `python -m simulasyon.generate_scenarios --seeds 100-109 200-204`
- CSV sütunları Halid'in onayını bekleyen taslaktır.

## Sonuç sütunları

Bekleme ölçümleri 300. saniyeden sonra gelen araçlar, diğerleri 300-3900. saniyeler içindir.

| Sütun | Birim | Anlamı |
|---|---|---|
| `vehicle_count` | araç | Beklemesi ölçülen araç sayısı |
| `avg_/p95_/max_waiting_time_s` | sn | Aracın yolda durduğu toplam süre |
| `avg_/p95_/max_total_waiting_time_s` | sn | Yolda bekleme + yola giriş gecikmesi |
| `avg_queue_length`, `max_queue_length` | araç | Sekiz şeritteki toplam kuyruk (saniyede bir ölçülür) |
| `throughput` | araç | Yolculuğunu bitiren araç sayısı |
| `phase_changes` | adet | Başlatılan yeşil faz değişimi |
| `override_count` | adet | Güvenlik katmanının müdahalesi |
| `safety_violations` | adet | Bağımsız denetimin bulduğu ihlal (ısınma dahil) |
| `remaining_vehicles` | araç | Süre sonunda hâlâ yolda olan |
| `not_entered_count` | araç | Süre sonunda yola hiç girememiş olan |

## Henüz yapılmadı

Rule-Based denetleyici ve karşılaştırma.
