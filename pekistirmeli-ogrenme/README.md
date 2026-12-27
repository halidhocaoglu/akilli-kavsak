# Akıllı Kavşak — AI-P0

İstinye Üniversitesi Yazılım Mühendisliği bitirme projesinin Oğuz'a ait AI temeli.
Amaç, tek dört kollu kavşakta pekiştirmeli öğrenme ile sinyalizasyonun bilimsel
olarak değerlendirilmesine hazırlıktır. Gerçek trafik altyapısı kapsam dışındadır.
Bu teslim yapılandırma, geçici arayüz ve deterministik mock testleriyle sınırlıdır.

Oğuz: RL ortamı, durum/eylem/ödül tasarımı, DQN, eğitim, çıkarım ve AI testleri.
Meryem: SUMO ağı, talep, senaryolar, TraCI, ölçümler, baz kontrolcüler ve bağımsız
güvenlik katmanı. Halid: ortak mimari, backend/frontend, deney yönetimi, depolama,
entegrasyon ve dağıtım. Bu teslimde yalnızca AI dosyaları eklendi.

Depo kökünden mevcut sanal ortamla:

```sh
source .venv/bin/activate
python -m pip install -r pekistirmeli-ogrenme/requirements-test.txt
python -m pip install --no-build-isolation --no-deps ./pekistirmeli-ogrenme
python -m pip check
python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests
python -c 'import json; from rl_engine.runtime import inspect_runtime; print(json.dumps(inspect_runtime(), indent=2))'
```

Mevcut ortam Python **3.11.18**. AI paketinin `>=3.11` alt sınırı standart
kütüphanedeki `tomllib` içindir; ekibin ortak Python sürümü hâlâ onay bekliyor.
Ekip daha eski sürüm seçerse bu bağımlılık kararı yeniden ele alınmalıdır.
Üretim bağımlılığı yoktur; test için pytest kullanılır. SUMO/TraCI paketlerinin
çalışan 1.29.0 sürümleri korunmuştur. CPU varsayılandır. PyTorch henüz kurulmadı;
MPS ve PyTorch CPU işlemi bu teslimde doğrulanmış değildir.

Kaynak kod değiştikten sonra yerel paketi aynı komutla yeniden kurun. Bu
çalıştırma ortamında editable kurulumun import kancası etkinleşmediği için
normal yerel kurulum tercih edildi. Paket import testi kaynak dizininden
bağımsız bir Python sürecinde kurulan paketi de doğrular.

`configs/ai_p0.toml` dört ayrı kategori içerir: ekipçe bildirilen simülasyon,
geçici AI önerileri, deney protokolü ve çözümlenmemiş entegrasyon alanları.
TOML'de bulunmayan entegrasyon alanları Python'da `None` olur. Bunlar üretim
varsayılanı değildir. Doğrulama, üretim entegrasyonunun hazır olduğunu göstermez.

Mock testleri yalnızca açıkça etiketlenmiş iki hayalî şerit ve üç sentetik kare
kullanır; sekiz gerçek giriş şeridini tanımlamaz. SUMO dinamiği, ödül, güvenlik
kontrolcüsü, eğitim ortamı veya performans sonucu üretmez. Ağ/rota/senaryo
dosyaları depoda olmadığı için gerçek SUMO entegrasyon testi yapılmadı.

- [Mimari ve kararlar](docs/AI_ARCHITECTURE.md)
- [Simülasyon sözleşmesi ve Meryem soruları](docs/AI_INTEGRATION_CONTRACT.md)
- [Deney protokolü](docs/AI_EXPERIMENT_PROTOCOL.md)
- [Çıkarım, metadata ve Halid soruları](docs/AI_INFERENCE_CONTRACT_PROPOSAL.md)
- [Sınırlı geliştirme planı](docs/AI_DEVELOPMENT_PLAN.md)
- [Gerçek kontroller ve teslim raporu](docs/AI_P0_REPORT.md)
