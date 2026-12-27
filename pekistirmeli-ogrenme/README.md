# Akıllı Kavşak — AI-P0 / AI-P1 / AI-P2

İstinye Üniversitesi Yazılım Mühendisliği bitirme projesinin Oğuz'a ait AI temeli.
Amaç, tek dört kollu kavşakta pekiştirmeli öğrenme ile sinyalizasyonun bilimsel
olarak değerlendirilmesine hazırlıktır. Gerçek trafik altyapısı kapsam dışındadır.
AI-P0 yapılandırma ve geçici arayüz temelini; AI-P1 mevcut adapter üzerinden
Gymnasium ortamını kapsar. AI-P2 yapılandırılabilir durum/normalizasyon, eylem
kodlama ve geçici ağırlıklı ödül adayını ekler. Doğrulama deterministik mock ile
sınırlıdır; gerçek SUMO entegrasyonu veya bilimsel doğrulama değildir.

Oğuz: RL ortamı, durum/eylem/ödül tasarımı, DQN, eğitim, çıkarım ve AI testleri.
Meryem: SUMO ağı, talep, senaryolar, TraCI, ölçümler, baz kontrolcüler ve bağımsız
güvenlik katmanı. Halid: ortak mimari, backend/frontend, deney yönetimi, depolama,
entegrasyon ve dağıtım. Bu teslimde yalnızca AI dosyaları eklendi.

Depo kökünden mevcut sanal ortamla:

```sh
source .venv/bin/activate
python -m pip install -r pekistirmeli-ogrenme/requirements-test.txt
python -m pip install -r pekistirmeli-ogrenme/requirements-runtime.txt
python -m pip install --no-build-isolation --no-deps ./pekistirmeli-ogrenme
python -m pip check
python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests
python -c 'import json; from rl_engine.runtime import inspect_runtime; print(json.dumps(inspect_runtime(), indent=2))'
```

Mevcut ortam Python **3.11.18**. AI paketinin `>=3.11` alt sınırı standart
kütüphanedeki `tomllib` içindir; ekibin ortak Python sürümü hâlâ onay bekliyor.
Ekip daha eski sürüm seçerse bu bağımlılık kararı yeniden ele alınmalıdır.
AI-P1 için Gymnasium 1.4.0 ve NumPy 2.4.6; test için pytest 9.2.0 kullanılır.
Çözülen çalışma zamanı sürümleri `requirements-runtime.txt` içinde kayıtlıdır;
bu dosya ortak ekip/çok platformlu lock değildir. SUMO/TraCI paketlerinin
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

AI-P1 ortamı `rl_engine.environment.TrafficSignalEnv` sınıfıdır. Kurucuya mevcut
AIConfig, her çağrıda yeni adapter veren bir factory, açık ObservationSchema,
RewardCalculator, senaryo, EpisodeContext, başlangıç seed'i ve açık zaman sınırı
(veya None) sağlanır. Üretim şeması veya ödülü için varsayılan yoktur.
`reset(seed=..., options={"scenario": ...})` gözlem/info; `step(action)` gözlem,
ödül, terminated, truncated ve info döndürür. Eylem seçimi info içindeki
`valid_actions` veya `action_mask` değerlerini kullanmalıdır. Boş geçerli eylem
kümesi otomatik bir güvenlik/geçiş politikası başlatmaz.

Ayrıntılı ortam, seed, kaynak kapatma ve ödül sözleşmeleri
[mimari belgesinde](docs/AI_ARCHITECTURE.md#ai-p1-ortam-temeli);
güncel test sonuçları ve AI-P2 giriş koşulları
[geliştirme planındadır](docs/AI_DEVELOPMENT_PLAN.md).
AI-P0 raporu önceki fazın tarihsel kaydı olarak korunmuştur.

AI-P2 için `rl_engine.candidate_config.load_candidate_config(path, config)` mevcut
AIConfig yanında ayrı ve isteğe bağlı araştırma yapılandırmasını okur.
`configs/synthetic_candidate.toml` yalnızca sentetik şerit, sınır, ölçek ve ödül
katsayıları içerir; üretimde otomatik yüklenmez. Dönen `candidate.schema` mevcut
ortama, `CandidateWeightedReward(candidate.reward)` mevcut ödül arayüzüne verilir.
Boyut `schema.dimension`, eylem sayısı `env.action_space.n` üzerinden alınır.

Sekiz sentetik şeridin üç şerit özelliği, dört hedef yeşilin one-hot kodlaması
ve faz süresi örnekte 29 boyut üretir. İki sentetik şeritle aynı gruplar 11 boyut
üretir; model boyutu sabitlenmedi. Normalizasyon yalnızca açık identity/scale/
minmax parametreleriyle yapılır; fit, veri sızıntısı veya sessiz kırpma yoktur.
Gözlem ve ödül seçimleri üretim için onay bekliyor. Aday ödül ayrıntıları
`step` sonucundaki `info["reward_breakdown"]` alanındadır. Durum, eylem ve ödül
ayarları `candidate.to_metadata()` ile JSON'a uygun biçimde alınabilir.
