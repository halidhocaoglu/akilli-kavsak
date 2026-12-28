# Akıllı Kavşak — AI-P0 / AI-P1 / AI-P2 / AI-P3 / AI-P4

İstinye Üniversitesi Yazılım Mühendisliği bitirme projesinin Oğuz'a ait AI temeli.
Amaç, tek dört kollu kavşakta pekiştirmeli öğrenme ile sinyalizasyonun bilimsel
olarak değerlendirilmesine hazırlıktır. Gerçek trafik altyapısı kapsam dışındadır.
AI-P0 yapılandırma ve geçici arayüz temelini; AI-P1 mevcut adapter üzerinden
Gymnasium ortamını kapsar. AI-P2 yapılandırılabilir durum/normalizasyon, eylem
kodlama ve geçici ağırlıklı ödül adayını ekler. Doğrulama deterministik mock ile
sınırlıdır; gerçek SUMO entegrasyonu veya bilimsel doğrulama değildir. AI-P3,
bağımsız test edilebilir standart DQN ajanını ekler. AI-P4 bölüm bazlı eğitim,
izole validasyon, checkpoint/resume, JSON deney çıktıları ve sınırlı sentetik
CLI ekler. Üretim SUMO eğitimi ve bilimsel trafik değerlendirmesi yapılmadı.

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
çalışan 1.29.0 sürümleri korunmuştur. AI-P3 için PyTorch 2.16.0 mevcut `.venv`
içine kuruldu; NumPy 2.4.6 ile dönüşüm ve CPU/MPS ileri-geri yayılım doğrulandı.
CPU varsayılandır; açık MPS isteği kullanılamıyorsa sessiz fallback yapılmaz.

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
- [AI-P4.2 bağımsız çıkarım sözleşmesi ve doğrulama](docs/AI_P4_2_INFERENCE.md)
- [AI-P4.3 deney analizi ve istatistik sözleşmesi](docs/AI_P4_3_EXPERIMENT_ANALYSIS.md)
- [AI-P4.4 CPU/MPS gerçek benchmark ve kaynak raporu](docs/AI_P4_4_PERFORMANCE_REPORT.md)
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

AI-P3 bileşenleri `rl_engine.dqn` altındadır. `load_dqn_config` ayrı
`configs/dqn_candidate.toml` araştırma adayını okur. `DQNAgent.from_env(env,
settings, seed=...)` mevcut schema/action alanlarını kullanır; 29/4 varsaymaz.
`select_action` geçerli maskeyle epsilon-greedy seçim; `predict` eğitim durumunu
değiştirmeyen greedy çıkarımdır. `remember` selected/requested eylem indeksini
saklar; applied faz indeks yerine yazılmaz. `optimize` minimum replay boyutundan
sonra yalnızca bir minibatch güncellemesi yapar. Bölüm yönetimi AI-P4'e bırakıldı.

ReplayTransition son gözlemin kaynağını açıkça `step` veya `final` olarak ister.
Auto-reset gözlemi reddedilir. Gerçek terminal bootstrap yapmaz; yalnızca
truncated olan geçiş, doğrulanmış final gözlem ve devam maskesi gerektirir.
Mevcut ortam bitişte action_mask'i boşalttığından, zaman sınırında bu boş maske
devam maskesi diye kullanılamaz. Eksik devam bilgisi açık ReplayError üretir;
üretim sözleşmesi/AI-P4 entegrasyonu bunu tamamlamalıdır.

Codex sandbox içinde PyTorch/oneDNN ARM64 importu Xbyak hatasıyla abort etti.
Aynı paket sandbox dışında CPU ve MPS ile çalıştı; testler Codex'in onaylı
sandbox dışı komutuyla doğrulandı. Yerel terminal/VSCode için paket veya global
ayar değişikliği gerekmedi. Sonuçlar ve çalıştırılan komutlar
[geliştirme kaydında](docs/AI_DEVELOPMENT_PLAN.md#ai-p3-doğrulama-ve-teslim-kaydı).

AI-P4 `rl_engine.training.Trainer` üzerinden mevcut ortama bağlanır. Factory
`(scenario, seed, EpisodeContext) -> yeni TrafficSignalEnv` döndürür. Ayrı
`configs/training_synthetic.toml`, AI-P0 ve AI-P2 ayarlarını birleştirir; dosyaları
değiştirmeden eğitim/validasyon seed protokolünü kurar. 100/101 eğitim, 200
validasyon içindir; 1/2/3 yalnızca son değerlendirmeye ayrılmıştır. Bu seçimler
sentetik tesisat kontrolüdür, üretim deney tasarımı değildir.

AI dizininden mevcut ortamla sınırlı koşu ve resume:

```sh
../.venv/bin/python -m rl_engine.training --config configs/training_synthetic.toml --output-dir /tmp/ai-p4-first --device cpu --episode-budget 2
../.venv/bin/python -m rl_engine.training --config configs/training_synthetic.toml --output-dir /tmp/ai-p4-resume --device cpu --resume /tmp/ai-p4-first/synthetic-plumbing/episode-000002.aktrain
```

Her çıktı dizini yeni olmalıdır; komutlar aynı dizine tekrar yazmayı reddeder.
`--episode-budget` yalnızca bu çağrıyı bölüm sınırında durdurur; toplam hedef
konfigürasyonda değişmez. Resume için aynı deney ayarları ve yeni çıktı kökü
veya deney kimliği gerekir. `--device mps` açık cihaz eşlemesidir; CPU ile aynı
bit sonuç vaat edilmez. CLI yalnızca sentetik factory sunar.

`run.json`, `events.jsonl`, `summary.json`, `best.json`; bölüm sınırındaki
`.aktrain` ve ayrı çıkarım `.akmodel` çıktıları oluşur. Varsayılan AI `results/`
ignored'dır; Git içindeki ignored olmayan çıktı yolu reddedilir. Gözlem/eylem,
ödül, kaynak kapatma, güvenli yükleme ve resume sınırları
[AI-P4 mimarisindedir](docs/AI_ARCHITECTURE.md#ai-p4-eğitim-checkpoint-ve-deney-çıktıları).

AI-P4.2 `rl_engine.inference.InferenceService` ile güvenilir inference-only
artifact yükleme, şema sürümlü ve önceden kodlanmış gözlemden maskeli greedy
tahmin ve izole model metadata'sı sunar. CPU/MPS açık seçilir; optimizer/replay
oluşturulmaz. Dönen hedef faz taleptir; safety veya backend transport sözleşmesi
uygulanmaz. Başarısız replacement önceki modeli korur. Girdi, lifecycle, güvenlik
ve test kapsamı [AI-P4.2 belgesindedir](docs/AI_P4_2_INFERENCE.md).

AI-P4.3 `rl_engine.analysis` altında sürümlü koşu kayıtları, yapılandırılabilir
deney matrisi, bütünlük raporu, koşu düzeyinde özetler ve senaryo/seed eşli
kontrolcü karşılaştırmaları sunar. Yerel RNG ile bootstrap CI keşif amaçlıdır;
üç seed için küçük örnek uyarısı korunur. JSON/CSV yalnız yeni ve kaynak dışında
uygun çıktı dizinine yazılır; başarısız/eksik kayıtlar korunur. Gerçek trafik
sonucu veya ortak backend/CSV onayı değildir. [Şema, yöntemler ve test kaydı](docs/AI_P4_3_EXPERIMENT_ANALYSIS.md).

AI-P4.4 `rl_engine.benchmark` mevcut adayla sınırlandırılmış CPU/MPS network,
çıkarım servisi, artifact load ve optimizer sürelerini ölçer. Şema boyutu
yapılandırmadan gelir; aynı ağırlık/girdiler, warm-up ve senkronizasyon kullanılır.
Yeni/Git dışı veya ignored çıktı dizini zorunludur. Mevcut M2/128×128 adayında
CPU daha düşük gecikme verdi; bu trafik başarısı veya başka cihaz kapasitesi
iddiası değildir. [Gerçek ölçümler ve sınırlamalar](docs/AI_P4_4_PERFORMANCE_REPORT.md).
