# AI-P4.2 — Bağımsız DQN çıkarımı

Bu teslim yerel Python arayüzüdür; backend transport sözleşmesi değildir.
Gerçek SUMO adapteri, safety, API sunucusu veya eğitilmiş trafik modeli içermez.
Üretim gözlem şeması ve eylem onayı hâlâ ekip kararıdır; 29/4 sabitlenmez.

## Bileşenler ve kullanım sözleşmesi

`rl_engine.inference.InferenceService(candidate, dqn, validation, device=...)`
mevcut ResearchCandidate ve DQNConfig ile açık `ValidationContract` alır.
Bu son sözleşme güvenilir koşu ayarlarından sağlanır: toplam episode üst sınırı,
episode adım sınırı, validation sıklığı, sıralı scenario/seed çiftleri, sentetik
etiket ve model seçim metric/direction. Artifact'ın kendi iddialarından beklenen
sözleşme türetilmez. TrainingSetup veya Trainer gerektirmez.

| İşlem | Girdi / çıktı |
|---|---|
| `load_model(checkpoint_path)` | Güvenilir `.akmodel` yolu → izole `ModelMetadata` |
| `predict(observation, valid_actions, include_q_values=False)` | `EncodedObservation` + boolean ndarray maske → `PredictionResult` |
| `get_model_metadata()` | Yüklü modele ait, iç içe alanları da kopyalanmış metadata |

`EncodedObservation(values, schema_version)` **önceden kodlanmış ve normalize
edilmiş** tek vektördür. Sürüm `candidate.schema.output_version`; değerler tam
`schema.feature_names` sırasındadır. Raw Observation doğrudan kabul edilmez;
çağırıcı mevcut `schema.encode(raw_observation)` ile yalnız bir kez kodlamalıdır.
Çıkarım tekrar ölçeklemez, fit etmez, kırpmaz ve eksik ölçüm doldurmaz.
Kodlanmış vektör içinden doğru veri kaynağı/normalizasyon geçmişi kanıtlanamaz;
semantik doğruluk çağırıcı ve ortak şema sözleşmesinin sorumluluğudur.

Vektör `(schema.dimension,)` şekilli, şemanın float32/float64 dtype'ında,
sonlu ve tanımlı normalize sınırlar/one-hot kuralları içinde olmalıdır. DQN için
float32'ye dönüşümde taşma da reddedilir. Maske `(action_count,)` şekilli gerçek
boolean NumPy ndarray olmalıdır; liste, sayısal maske ve boş geçerli küme reddedilir.
Maske simülasyon safety sağlayıcısından gelir; çıkarım yeni güvenlik kuralı üretmez.

`PredictionResult` frozen kaydında:

- `selected_action_index`: geçerli eylem indeksi.
- `requested_target_green_phase`: ActionCodec ile eşlenmiş **talep**; applied faz değil.
- `model_id`, `model_version`: doğrulanmış payload SHA-256 kimliği/sürümü.
- `q_values`: istendiyse tüm eylemlerin **maskelenmemiş** sonlu Q değerleri,
  eylem indeksi sırasıyla tuple; geçersiz eylemlerin değerleri de dahildir.
  Olasılık, ölçülmüş performans veya güvenlik onayı değildir. Varsayılan `None`.

Greedy seçim yalnız True maskeli eylemleri dikkate alır. Eşit maksimumda en küçük
eylem indeksi seçilir; epsilon veya RNG çekilişi yoktur. Ağ eval, gradyansız ve
`torch.inference_mode()` içindedir. Optimizer/replay oluşturulmaz; mevcut ajan,
sayaç, optimizer, replay ve Python/NumPy/PyTorch CPU/MPS RNG durumu değişmez.
Çağıranın gözlem ve maskesi de değiştirilmez.

## Güvenli yükleme ve yaşam döngüsü

Ortak `rl_engine.artifacts` modülü AI-P4 biçimini ve doğrulamasını tekrar kullanır.
Eski `training.checkpoint.load_inference(path, setup)` aynı ortak yükleyiciye
ince wrapper olarak bağlıdır; eğitim/resume arayüzleri korunmuştur. Çıkarım
modülünü import etmek eğitim orkestrasyonunu, TraCI veya backend'i import etmez.

Kontroller: magic, artifact kind/schema, boyut ve SHA-256, sınırlı ZIP boyutu,
`torch.load(..., map_location="cpu", weights_only=True)`, metadata alanları,
tam candidate/şema/özellik sırası/normalizasyon/eylem eşlemesi, DQN ayarları,
bağımlılık sürümleri, provenance, validation/seçim tutarlılığı ve tensor
ad/shape/dtype/sonluluk kontrolü. Training `.aktrain`, sıradan pickle ve
desteklenmeyen sınıflar reddedilir; unrestricted fallback yoktur.
Metadata bütünlük bilgisi, aynı okumada doğrulanan payload baytlarından gelir.

**Python sürümü tam eşit olmalıdır**; 3.11.18 ↔ 3.12.16 yükleme reddedilir.
Torch/NumPy/Gymnasium/eclipse-sumo/TraCI/sumolib sürümleri de tam karşılaştırılır.
Bu mevcut artifact sözleşmesidir; standalone çıkarım için SUMO süreci gerekmez,
ancak sürüm metadata'sındaki paketlerin kurulu olması hâlâ gerekir.

Checksum bozulmayı tespit eder; keyfî güvenilmeyen artifact'ın kaynağını
doğrulamaz. Yalnız ekipçe güvenilen yerel artifact'lar yüklenmelidir. Dosya
yolu yetkilendirmesi, artifact deposu ve erişim denetimi gelecekte backend'e aittir;
bu arayüz rastgele uzaktan dosya yükleme uç noktası olarak yayınlanmamalıdır.

Model önce tamamen ayrı yüklenir ve doğrulanır, sonra tek model yuvası değiştirilir.
İlk başarısız yüklemede model yoktur; başarısız replacement önceki modelin
ağırlıklarını, metadata'sını ve kimliğini korur. Başarıda model/metadata birlikte
değişir. Otomatik fallback, rastgele eylem veya model ikamesi yapılmaz.

| Hata türü | Davranış |
|---|---|
| `ModelNotLoadedError` | Başarılı load öncesinde predict/metadata reddedilir |
| `ModelLoadError` | Dosya, restricted yükleme veya uyum hatası; neden `__cause__` içinde |
| `ObservationError` | Girdi tipi/sürüm/dtype/şekil/sınır/sonluluk/one-hot uyumsuzluğu |
| `ActionError` | Hatalı veya boş maske; eylem üretilmez |
| `ConfigurationError` / `DependencyError` | Hatalı sözleşme/cihaz veya kullanılamayan MPS |
| `InferenceError` | Runtime ağ hatası veya sonlu olmayan Q; sonuç üretilmez |

Yalnız açık `device="cpu"` veya `device="mps"` kabul edilir. Kullanılamayan
MPS CPU'ya düşmez. CPU artifact'ının MPS'e eşlenmesi açıkça yapılabilir;
donanımlar arasında bit düzeyinde eşit Q sonucu vaat edilmez. Aynı yüklenmiş
model/cihaz/girdi için tekrarlar deterministiktir.

Çağrılar sahibi tarafından **seri** yürütülmelidir. Bu modül thread-safe servis,
eşzamanlı model registry'si veya worker havuzu sunmaz; lifecycle garantisi
serileştirilmiş çağrılar içindir. Tek model yuvasına erişim iç uygulama detayıdır.

## Metadata ve eksik bilgiler

`ModelMetadata`: algoritma, artifact schema, tam observation schema, input boyutu,
özellik sırası/normalizasyon, action mapping, ağ mimarisi, gerçek yazılım sürümleri,
Git commit/dirty ve created_at, DQN ayarları, validation/seçim, bütünlük ve cihaz.
İç içe mutable alanlar her dönüşte deepcopy edilir; frozen dış kayıt ve tuple
sonuçlar iç modelin değiştirilmesine erişim sağlamaz.

Kimlik `sha256:<payload digest>`, sürüm aynı digest'tir; iş sürümü/release etiketi
uydurulmaz. AI-P4 inference artifact'ında tam eğitim ayarları, eğitim seed/senaryo
manifest'i veya eğitim tamamlanma durumu yoktur: `training_configuration=None`.
DQN ayarları ve mevcut provenance korunur; eksik kayıtlar tahmin edilmez.
`synthetic_validation_selected` / `validation_selected` yalnız mevcut seçimi
bildirir; training completed veya trafik performansı iddiası değildir.

## Doğrulama kaydı

28.12.2026'da başlangıçtaki değişmemiş 263 regresyon testi Python 3.12.16 ve
3.11.18 altında ayrı ayrı yeniden çalıştırılıp geçti. Son uygulamada 81 yeni
çıkarım testi vardır; mevcut testler değiştirilmedi.

| Ortam | Tam suite | Hata / skip / uyarı | Süre |
|---|---|---|---|
| Python 3.12.16 ARM64 | **344 geçti** = 263 mevcut + 81 yeni | 0 / 0 / 0 | 13.83 s |
| Python 3.11.18 ARM64 | **344 geçti** = 263 mevcut + 81 yeni | 0 / 0 / 0 | 13.79 s |

Komutlar depo kökünden `.venv312/bin/python` ve `.venv/bin/python` ile açıkça
çalıştırıldı; her ikisinde de argümanlar:

```text
-m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests --capture=tee-sys -W error
```

Her iki ortamda CPU ve **gerçekten kullanılabilir MPS** üzerinde tekrarlar,
masked greedy/tie-break ve RNG/training-state koruması geçti; MPS testleri
atlanmadı. Testler mevcut eğitim hattı artifact'ını ve eski load_inference
çıktısını karşılaştırır; dinamik 1/3/7 giriş ve 2/3/5 eylem boyutları, float64→32,
yalnız bir kez normalizasyon, restricted deserialization, tam Python sürüm
reddi, bozuk metadata/tensor, replacement ve metadata izolasyonu kontrol edildi.
Geçerli fakat çok büyük sonlu ağırlıkların runtime taşması da açık hata üretir.

Torch 2.16.0, NumPy 2.4.6, Gymnasium 1.4.0; eclipse-sumo/TraCI/sumolib 1.29.0
ve pytest 9.2.0 iki ortamda aynıdır. İki `pip check` de `No broken requirements
found` verdi. Sandbox'taki yazılamayan pip cache için araç uyarısı alındı;
bu test uyarısı veya dependency uyuşmazlığı değildir. Paket/requirements değişmedi.

Yeni test artifact'ları yalnız pytest geçici dizinlerinde, mevcut sınırlı sentetik
factory/eğitim hattıyla üretilir. Gerçek trafik modeli veya SUMO deneyi yoktur.
PyTorch sandbox içinde Xbyak ARM64 hatası verdiği için doğrulamalar onaylı sandbox
dışı komutlarla yürütülür; paket/env/sürüm veya global ayar değiştirilmez.

## Dosyalar ve Git sınırı

İlk belge checkpoint'i `60e91a9e6d56955d45405fa15bb616621ce37bdf`,
`docs(ai): review simulation integration contracts and readiness` mesajıyla
yalnız simülasyon inceleme raporunu içerir. Normal push sonrası feature dalının
yerel ve gerçek uzak HEAD'i eşit, upstream 0/0 ve çalışma ağacı temiz doğrulandı.
Kullanıcının verdiği Git kimliği yalnız o commit komutunda kullanıldı; kalıcı
kimlik/auth ayarı değiştirilmedi. AI-P4.2 değişiklikleri commit/push edilmedi.

Tüm yollar `pekistirmeli-ogrenme/` altındadır:

| Durum | Dosya |
|---|---|
| Yeni | `rl_engine/inference.py` |
| Yeni | `rl_engine/artifacts.py` |
| Yeni | `tests/inference/__init__.py` |
| Yeni | `tests/inference/conftest.py` |
| Yeni | `tests/inference/test_inference.py` |
| Yeni | `docs/AI_P4_2_INFERENCE.md` |
| Değişti | `rl_engine/errors.py` |
| Değişti | `rl_engine/training/checkpoint.py` |
| Değişti | `README.md` |
| Değişti | `docs/AI_INFERENCE_CONTRACT_PROPOSAL.md` |

Kaynak/şema kontrolleri ve tracked/untracked dosyalar için whitespace kontrolü
temizdir. AI-P4.2 için staged dosya yoktur; shared veya simülasyon dosyası
değiştirilmedi. Sanal ortamlar, cache'ler ve üretilmiş artifact'lar değişiklik
listesine dahil değildir. AI-P4.3 veya AI-P5 başlatılmadı.

## Backend ve sonraki aşama

Halid ile transport, JSON/error görünürlüğü, artifact yol izinleri/deposu,
kimlik/release sürümleme, eksik training manifest'i ve eşzamanlı çağrı sahipliği
kesinleşmelidir. Meryem ile gerçek ölçüm/şema, karar anı/maskesi, safety feedback,
final/continuation ve seed sözleşmeleri [inceleme raporunda](AI_SIMULATION_INTEGRATION_REVIEW.md)
açıktır. Bu modül bunları çözmüş sayılmaz. AI-P4.3 yalnız sonraki kapsamın ayrıca
yetkilendirilmesiyle başlayabilir; gerçek SUMO entegrasyonuna hazır olunduğu iddia edilmez.
