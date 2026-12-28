# Backend çıkarım ve model metadata önerisi

Halid'in değerlendirmesine sunulmuştur; onaylanmış API, servis veya model yoktur.
Bu belge arayüz önerisidir; backend kodu değiştirilmedi. Çıkarım eğitimden ayrı
çalışmalı ve SUMO'yu doğrudan kontrol etmemelidir. Dönen faz yalnızca güvenlik
katmanına gönderilebilecek bir taleptir.

## Aday işlemler

| İşlem | Amaç / aday sözleşme |
|---|---|
| load_model(checkpoint_path) | İzinli artifact deposundan model yükle; bütünlük, biçim ve metadata uyumunu doğrula |
| predict(observation, valid_actions) | Şema ve boyutu doğrulanmış gözlemden, geçerli indeksler içinde eylem seç |
| get_model_metadata() | Yüklü modelin sürüm ve şema bilgilerini döndür |

İşlem adları ve Python içi çağrı / ayrı worker / HTTP seçimi kesin değildir.
Girdi adayları: observation_values, observation_schema_version, valid_actions
veya tek bir action_mask gösterimi; gözlem şemasında gerekirse current_phase.
Özellik sırası/normalizasyon metadata ile birebir uyumlu olmalı. Eksik ölçüm
ve None değerlerinin vektöre çevrilmesi henüz tanımlı değildir; sessiz sıfırlama
yapılmamalı. Maske boyutu eşlemeye uymalı, değerler boolean olmalı; indeksler
benzersiz ve aralık içinde olmalı. Eşzamanlı maske ve indeks gönderimine dair
tek kaynak/öncelik kuralı ekipçe belirlenmeli.

Çıktı adayları: selected_action_index, requested_target_green_phase,
model_version, isteğe bağlı q_values; başarısızlıkta kontrollü error.code,
error.message ve request_id. Başarı ve hata aynı yanıtta birleştirilmemeli.
Q değerleri performans ölçütü değildir. Model yüklü değilken tahmin üretilmez.

| Aday hata kodu | Önerilen davranış |
|---|---|
| MODEL_NOT_LOADED | Tahmin verme; açık yükleme gereksinimi bildir |
| INVALID_OBSERVATION | Eksik, yanlış boyutlu veya NaN/Inf girdiyi reddet |
| SCHEMA_MISMATCH | Şema/normalizasyon/özellik sırası uyuşmazlığını reddet |
| INCOMPATIBLE_MODEL | Biçim, algoritma, runtime veya model sürümü uyumsuzluğunu reddet |
| UNSUPPORTED_ACTION | Aralık dışı/tekrarlı indeks veya hatalı maskeyi reddet |
| NO_VALID_ACTION | Eylem üretme; güvenlik katmanının bekleme davranışı ekipçe belirlenecek |
| CHECKPOINT_INVALID | Eksik/bozuk/izin dışı artifact veya bütünlük uyuşmazlığını reddet |
| INFERENCE_FAILED | İç hatayı logla, istemciye kontrollü hata ver |

HTTP durum kodları, hata ayrıntılarının görünürlüğü ve retry/fallback politikası
Halid ile kararlaştırılmalı. API bu aşamada uygulanmadı. Rastgele eylem veya
sessiz mock/model ikamesi yapılmamalı. Checkpoint yükleme yalnızca güvenilir
ekip artifact'larından ve kısıtlı biçimde yapılmalı; biçim kararı açık.

## Aday metadata şeması

Aşağıdaki tablo bir alan önerisidir; eğitilmiş bir modele ait kayıt değildir.
Model bulunmadığından bilinmeyen değerler **null / unresolved** kalır. Alan
adları İngilizcedir. Eğitim tamamlandığında zorunluluklar ayrıca onaylanmalı.

| Alan | Aday tür / mevcut durum |
|---|---|
| model_id, model_version | string; unresolved |
| algorithm | string; gelecekte DQN önerisi, mevcut model yok |
| checkpoint_format_version | string; unresolved |
| observation_schema_version | string; unresolved; mock şeması üretim için kullanılamaz |
| observation_dimension | integer; unresolved |
| observation_feature_ordering | string array; unresolved |
| normalization_configuration | object; unresolved |
| action_mapping | index→phase object; 0→0,1→3,2→6,3→9 önerisi, onaysız |
| network_architecture_configuration | object; unresolved |
| training_configuration | object; unresolved |
| training_seeds, validation_seeds | integer arrays; henüz seçilmedi |
| reserved_evaluation_seeds | integer array; bildirilen rezerv 1,2,3 |
| training_scenario_identifiers | versioned string array; unresolved |
| training_completion_status | enum; mevcut eğitim yok, model kaydı üretilmedi |
| pytorch_version, python_version | string; modelin gerçek eğitim ortamı, unresolved |
| sumo_version, traci_version | string; modelin gerçek eğitim ortamı, unresolved |
| created_at | UTC ISO-8601 string; unresolved |
| git_commit_identifier | string; eğitim kodunun commit'i, unresolved |
| checkpoint_integrity | object: algorithm, digest, size_bytes; unresolved |
| metadata_schema_version | string; önerilen ek alan, unresolved |
| scenario_versions | object; önerilen ağ/rota/talep sürüm ve bütünlük bilgileri, unresolved |

Yerel Python/SUMO sürümleri bir modelin eğitim sürümleri olarak doldurulmaz.
Checkpoint bütünlük özeti için standart SHA-256 kullanımı adaydır; checksum
kaynağa güvenilirlik sağlamaz. Artifact yolu metadata ile backend arasında
tanımlanmalı, istemcinin rastgele yerel dosya yüklemesine izin verilmemeli.
Gerçek metadata JSON'u, checkpoint veya sahte eğitim durumu oluşturulmadı.

## Halid'e teknik sorular

1. `pekistirmeli-ogrenme/rl_engine` konumu ortak mimariye uygun mu; ortak Python
   sürümü ve bağımlılık yönetimi nasıl olacak? Yerel 3.11.18 adayını onaylıyor muyuz?
2. Çıkarım Python import'u, worker veya servis üzerinden mi bağlanacak;
   giriş/çıkış şemaları, maske biçimi, şema sürümleme ve hata kodları ne olacak?
3. Checkpoint biçimi, model sürümleme, metadata JSON şeması ve yükleme/uyumluluk
   kuralları nedir; model yaşam döngüsü ve eşzamanlı yükleme nasıl yönetilecek?
4. Model artifact'ları nerede saklanacak; bütünlük, erişim, saklama ve checkpoint
   seçimi nasıl yapılacak? Metadata ile artifact kimliği nasıl bağlanacak?
5. Deney kimliği, sonuç tablosu/CSV/JSON biçimi, senaryo sürümü ve metrik birimleri
   backend deney deposunda nasıl tutulacak; dışa aktarım beklentisi nedir?
6. Docker imajında Python, PyTorch CPU paketi ve SUMO/TraCI sürümleri nasıl
   sabitlenecek; Apple MPS olmadan aynı çıkarım sözleşmesi sağlanacak mı?

## AI-P2 metadata hazırlığı

Araştırma adayının state/action/reward ayarları `candidate.to_metadata()` ile
alınabilir. Bu bir eğitilmiş model kaydı değildir. Halid ile ileride ölçüm
şeması sürümü ile işlenmiş gözlem sürümü ayrı tutulmalı; tam özellik sırası,
birimler, one-hot kategorileri ve sabit normalizasyon parametreleri uyumluluk
denetimine dahil edilmelidir. Yalnızca 29 boyutu eşitlemek yeterli değildir.
Üretim input boyutu hâlâ onaysızdır. Fitted normalizasyon uygulanmadığından
saklanacak öğrenilmiş istatistik yoktur. Ödül ağırlık/mod/tanım metadata'sı da
deney konfigürasyonuna bağlanmalı. Servis, model veya checkpoint oluşturulmadı.

## AI-P3 ajan durumu ve çıkarım sınırı

Standart DQN ajanının `predict` işlemi greedy ve maskelidir; epsilon, replay,
optimizer, RNG veya sayaç değiştirmez. Bu yalnızca yerel sınıf arayüzüdür; backend
servisi veya eğitilmiş trafik modeli değildir. Validation/evaluation bağlamında
öğrenme işlemleri reddedilir. `agent.state_dict()` gelecekteki checkpoint için
izole network/optimizer/replay/RNG/config/schema durumunu verir; dosya yükleme ve
checkpoint lifecycle AI-P4'e aittir. Halid ile artifact biçimi ve tam metadata
uyumluluk denetimi hâlâ onay bekler. Checkpoint üretilmedi.

## AI-P4 yerel artifact sınırı

AI-P4 sınırlı sentetik koşularda ayrı `.aktrain` ve `.akmodel` üretir. İlki
bölüm sınırında eğitim resume'u; ikincisi çıkarım ağırlıkları ve doğrulama/seçim
metadata'sıdır. `training.checkpoint.load_inference(path, setup)` kısıtlı yükleme
ve uyumluluk denetiminden sonra eval/gradyansız QNetwork döndürür. Dönen ağın
Q değerlerine geçerli eylem maskesini uygulamak çıkarım çağırıcısına aittir.
Bu yardımcı backend API'si veya eğitilmiş trafik modeli değildir. Üretim
artifact deposu, erişim/kimlik doğrulama, model kimliği/sürümü, yaşam döngüsü ve
ortak metadata kabulü Halid ile kesinleşmelidir. Checksum güvenilir kaynak
kanıtı sağlamaz. [Biçim ve güvenlik sınırları](AI_ARCHITECTURE.md#checkpoint-biçimi-güvenlik-ve-resume).

## AI-P4.2 yerel Python uygulaması

Yukarıdaki bölümler önceki fazların tarihsel önerileridir. AI-P4.2 artık
`rl_engine.inference` altında `InferenceService`, `EncodedObservation`,
`PredictionResult`, `ValidationContract` ve `ModelMetadata` tiplerini sağlar.
Bu yerel sözleşme HTTP/JSON veya backend onayı değildir. `valid_actions` burada
boolean ndarray maskesidir; indeks listesi alternatifi ve transport önceliği
uygulanmadı. Gözlem önceden kodlanır/normalize edilir, tekrar dönüşüm yapılmaz.
Kimlik/sürüm içerik SHA-256'sıdır; eksik eğitim kayıtları doldurulmaz.
Ortak artifact doğrulaması ve eski loader wrapper'ı korunmuştur.
[Kesin Python arayüzü, hatalar, güvenlik ve test kaydı](AI_P4_2_INFERENCE.md).
