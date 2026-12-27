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
python -m simulasyon.run_experiment                # deneyleri ölçer, CSV yazar
sumo-gui -c simulasyon/senaryolar/medium_s1.sumocfg --delay 300   # izlemek için
```

## Dosyalar

| Dosya | Görevi |
|---|---|
| `config.py` | Ortak ID'ler, şerit sırası, eylem-faz eşleşmesi |
| `demand.json` | Araç sayıları, dönüş oranları, süreler, tohumlar |
| `generate_scenarios.py` | Trafik senaryolarını üretir |
| `simulation.py` | `start`, `step`, `reset`, `stop` ve ortak durum verisi |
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

## Bilinmesi gerekenler

- Araç sayıları gerçek veri değil, varsayımdır.
- 1, 2 ve 3 tohumları yalnızca nihai testler içindir.
- `waiting_time_s` anlık değerdir, birikimli sayaç değildir.
- Yeşil süreler geçicidir. Şu anki CSV sonuçları Fixed-Time sonucu olarak kullanılmamalıdır.
- CSV sütunları ekip onayı bekleyen taslaktır.

## Henüz yapılmadı

Güvenlik katmanı, Fixed-Time, Rule-Based ve otomatik testler.
