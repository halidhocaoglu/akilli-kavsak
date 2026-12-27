# AI mimarisi ve karar kayıtları

## Bilginin statüsü

**AI-P0 başlangıcında depoda doğrulanan:** commit `b6da20392382cdc7904c9ead9352177ecc68458f`,
yalnızca kök README ve .gitignore, yalnızca main dalı. Simülasyon, backend,
frontend, test, ortak bağımlılık dosyası ve AGENTS.md bulunmadı.

**Ekipçe bildirilen:** SUMO/TraCI 1.29.0; merkez; dört yol, sekiz giriş şeridi;
yeşil hedefler 0,3,6,9; low/medium/high; 3900 saniye toplam, 300 ısınma,
3600 ölçüm; final tohumları 1,2,3. Yerel paket sürümleri ayrıca doğrulandı.
Gerçek şeritler, senaryolar ve faz planları depo üzerinden doğrulanamadı.

**Önerilen:** AI konumu `pekistirmeli-ogrenme/`, Python paketi `rl_engine`,
eylem indeksi sırasıyla 0→0, 1→3, 2→6, 3→9. CPU varsayılanı ve arayüz adları
AI-P0 tasarımıdır. Ortak Python sürümü ve üretim sözleşmeleri ekip kararı bekler.

**Bilinmeyen:** gözlem boyutu/özellikleri/sırası/normalizasyonu, ödül katsayıları,
zamanlama, güvenlik/mask davranışı, gerçek şeritler ve CSV şeması.
Sekiz şeritten 29 boyutlu vektör türetilmedi.

## Sınırlar

`config.py`: donmuş veri sınıfları ve katı TOML yükleyicisi. Bilinmeyen anahtar,
eksik tablo/alan, yanlış tür, tutarsız süre, yinelenen/geçersiz faz ve tohum
çakışması kontrollü ConfigurationError üretir. Son değerlendirme için ayrılan
1,2,3 tohumları yapılandırmadan çıkarılamaz. Eğitim ve validasyon listeleri boş;
herhangi bir eğitim görevi çalıştırılmadan önce ayrı tohumlar seçilmelidir.

`adapters/contract.py`: vektörleştirilmemiş, şerit kimlikli ölçümler;
SimulationAdapter Protocol; PhaseRequest, ActionFeedback, StepResult.
Faz gözlemi sarı/all-red faz içerebilir; hedef talepler yalnızca izinli yeşiller.

`adapters/mock.py`: açık sentetik karelerin tekrarlanabilir oynatımı. Trafik
modellemez, rastgele sayı üretmez. Seed kayda alınır; aynı senaryo/seed/reset
aynı kareleri döndürür, farklı seed farklı trafik anlamına gelmez. Karelerin
şerit sırası, birimleri ve şema sürümü sabittir. Maske ve geri bildirim fixture
tarafından verilir; güvenlik politikası hesaplanmaz. `fail_on` kontrollü hata
enjeksiyonudur. Her sonuç `is_mock=True` ile işaretlenir.

`runtime.py`: Python ve kurulu dağıtım denetimi; eksik/uyuşmayan simülasyon
bağımlılığında DependencyError. Sessiz mock'a dönüş yoktur. PyTorch varsa CPU
işlemi ve MPS durumu raporlanır. Yoksa bu kontroller `None` olur.

`errors.py`: yapılandırma, eylem, gözlem, yaşam döngüsü, adapter ve bağımlılık
hataları. Hatalar başarı sonucu olarak döndürülmez; hata oluşan mock adımında
indeks ilerletilmez. Ağ bağlantısı veya üretim güvenlik kurtarma politikası
henüz uygulanmaz.

Gelecek ortam, agent, network, replay, rewards, training, evaluation ve inference
sınırları ayrı sorumluluklar olarak öngörülüyor. AI-P0'da bu bileşenler ve boş
yer tutucu modüller oluşturulmadı. Kaynak kontrolüne model, deney sonucu veya
sanal ortam eklenmez; AI dizininin yerel ignore kuralları bunu destekler.

## Bağımlılık ve Python kararı

P0 çalışma zamanı için standart kütüphane yeterliydi; pytest test gereksinimiydi.
AI-P1 ortamı için gerekçelendirilen Gymnasium/NumPy kararı aşağıdadır. PyTorch
ağ bileşenleri gerektiğinde; pandas/matplotlib gerçek sonuç analizi gerektiğinde
değerlendirilmeli. TensorBoard için henüz gereksinim yoktur. Ortak bağımlılık
yönetimi hâlâ ekip kararı bekler.

27.12.2026 PyPI JSON sorgusu: torch 2.16.0, Requires-Python >=3.11;
`torch-2.16.0-cp311-cp311-macosx_14_0_arm64.whl` mevcut. Yerel Python 3.11.18 ve
macOS 26.6.2/arm64 bu wheel etiketine aday olarak uyuyor; kurulum veya çalıştırma
testi yapılmadığından çalışma uyumluluğu kesinleşmiş değildir. PyTorch sürümü
kilitlenmedi ve ortak Python sürümü değiştirilmedi.

Kaynaklar: [PyPI torch meta verisi](https://pypi.org/pypi/torch/json),
[PyTorch kurulum](https://pytorch.org/get-started/locally/),
[MPS belgeleri](https://docs.pytorch.org/docs/main/notes/mps.html).
Değişebilen uyumluluk bilgisi paket kurulacağı zaman yeniden doğrulanmalıdır.

## AI-P1 ortam temeli

AI-P1 başlangıcı: `ozellik/yapay-zeka`, AI-P0 commit'i
`802feb6017a6faa8a63c7e699a059d5d7379d3af`, temiz çalışma ağacı. Yerel depoda yeni
simülasyon/uygulama modülü veya ek geliştirme yönergesi bulunmadı. Bildirilen
simülasyon parametreleri ve `configs/ai_p0.toml` aynen korundu.

`environment/traffic.py` içindeki TrafficSignalEnv, Gymnasium Env sınıfını ve
AI-P0 SimulationAdapter Protocol'ünü kullanır. Ortam kurulurken kaynak açılmaz.
Kurucuya verilen factory, her reset için yeni ve henüz initialize edilmemiş bir
adapter sağlamalıdır; kaynak oluştururken dönüşten önce hata verirse kendi
kısmi kaynaklarını temizlemek factory'nin sorumluluğudur. Gerçek TraCI adapteri
yazılmadı. Mevcut MockSimulationAdapter ve StepResult değiştirilmeden kullanıldı.

Reset semantiği: seed verilirse doğrulanıp kaydedilir; None ise açıkça sağlanmış
başlangıç/son seed tekrar kullanılır. Senaryo varsayılanı kurucudaki değerdir;
`options` yalnızca o reset için scenario değişikliğini kabul eder. Hatalı kullanıcı
girdisi mevcut bölümü kapatmaz. Başarılı reset önce eski adapteri kapatır, sonra
yeni adapterde initialize(scenario,seed) ve reset çağırır. Isınma atlanmaz;
reset'in üretimde ısınmayı nasıl yöneteceği hâlâ Meryem'in onayını bekler.

Step semantiği: Discrete alanı konfigürasyondaki eşleme uzunluğundan kurulur.
Python/NumPy tamsayı indeksleri kabul edilir, boolean/float/string reddedilir.
Adapterin güncel geçerli eylemleri okunur; kullanılamayan eylem talep veya advance
üretmeden reddedilir. İzinli indeks request_action üzerinden iletilir, advance
sonucu doğrulanır, şema ile kodlanır ve verilen ödül hesaplayıcısına gönderilir.
Info istenen indeks/hedefi, uygulanan indeks/hedefi, applied/deferred/overridden/
rejected durumunu, gerekçeyi, geçerli eylem/maskeyi, seed/senaryoyu, mock/sentetik
işaretlerini, gerçek adapter zamanını ve ölçüm penceresini taşır.

Zaman sınırı açık bir kurucu parametresidir: None sınır koymaz; sayısal değer
adapterin mutlak simulation_time_seconds saatine uygulanır. Gerçek 3900 saniye
bildirimi ile testlerdeki 1/2 saniyelik sentetik kesmeler aynı şey değildir.
Sınır advance sonrasında kontrol edilir; adapter adımının kesilmesi veya zamanın
uydurularak sınıra yuvarlanması yoktur. Adım/karar aralığı hâlâ belirsizdir.
Bu dış zaman sınırı truncated=True üretir. Adapterin gerçek terminal bayrağı
ayrı korunur; ikisi aynı adımda gerçekleşirse her iki bayrak da True kalır.
Adapter kaynaklı truncation da korunur. Zamanın ilerlememesi hata sayılır.

Yaşam döngüsü new→active→done; hata failed, açık kapatma closed durumudur.
Reset new/active/done/failed durumlarında yeni bir bölüm başlatabilir; closed
sonrası reset/step yasaktır. Bitişte adapter hemen kapatılır, son gözlem kopyası
okunabilir kalır. İşlem/şema/ödül hataları adapteri kapatıp asıl hatayı yükseltir.
Kapatma da başarısızsa iki hata BaseExceptionGroup içinde görünür kalır; handle
saklanır ve close ile tekrar denenebilir. Başarılı close idempotenttir. `with`
çıkışında da kaynak kapatma uygulanır. Başarısız kapatma başarı diye raporlanmaz.

`environment/schema.py`: ObservationSchema sürüm, açık şerit sırası, seçilmiş
FeatureSpec dizisi, float32/float64 dtype, kuyruk birimi ve sentetik işaret taşır.
Her özellik için alan, varsa şerit kimliği ve alt/üst sınır zorunludur. Boyut
özellik sayısından çıkar; sabit üretim boyutu yoktur. Şema/sıra/birim uyuşmazlığı,
eksik seçilmiş ölçüm, yanlış shape/dtype, NaN/Inf ve sınır dışı değer hata verir.
Eksik ölçüm sıfıra çevrilmez; normalizasyon veya kırpma uygulanmaz. Gözlem ve
maskeler dışarıya bağımsız kopyalarla verilir. Testteki üç özellikli, iki hayalî
şeritli şema üretim önerisi değildir. Sentetik şema ve reward üretim adapteriyle
karıştırılmamalıdır; etiket uyumu reset sırasında doğrulanır.

`rewards.py`: RewardCalculator, önceki yapılandırılmış Observation ve adapterin
StepResult kaydını alır. SyntheticConstantReward yalnızca açıkça verilen sonlu
bir fixture değerini döndürür; trafik metriği veya bilimsel sonuç değildir.
Diğer hesaplayıcılar enjekte edilebilir; sonuç sonlu gerçek skaler olmalıdır.
Üretim formülü/katsayıları ve ısınmada ödül biriktirme AI-P2/ekip kararıdır.

EpisodeContext seçimi zorunludur. Training/validation için seed hem ilgili
konfigürasyon listesinde bulunmalı hem final rezervinden uzak olmalıdır; boş
liste eğitim/validasyon izni vermez. Evaluation yalnızca rezerv seed'lerini
kabul eder. Mock_test ayrı bağlamdır ve yalnızca mock adapter kabul eder.
Testlerdeki seed ve ödüller deney tasarımı ya da sonuç üretmez.

Gymnasium 1.4.0 ve NumPy 2.4.6, Python 3.11.18 / macOS arm64 üzerinde kuruldu.
Gymnasium'un standart reset/step dönüşleri, Box/Discrete alanları ve env_checker
doğrulaması için bu bağımlılıklar gerekçelidir. Yalnızca temel paket kuruldu;
render, hazır oyun ortamı ve eğitim framework'ü eklenmedi. Dolaylı bağımlılıklar
cloudpickle 3.1.3, typing_extensions 4.16.0 ve Farama-Notifications 0.0.6.
AI'ye ait requirements-runtime.txt yerel doğrulanan sürümleri kaydeder; ortak
dependency kararı değildir. Python ve çalışan SUMO paketleri değiştirilmedi.

Kaynaklar: [Gymnasium Env API](https://gymnasium.farama.org/api/env/),
[zaman sınırları](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/),
[Gymnasium PyPI](https://pypi.org/project/gymnasium/).

## AI-P2 durum, eylem ve ödül adayı

Bu fazda AI-P1'in yaşam döngüsü, seed koruması, bitiş/kesilme ve cleanup davranışı
korunmuştur. Başlangıç commit'i 9fa7956; yerel dal ozellik/yapay-zeka. Yeni
simülasyon/uygulama kodu yok; önceki HTTP 403 nedeniyle ağ/push denenmedi.
`configs/ai_p0.toml` bildirilen bilgi olarak aynen kaldı. Aşağıdaki seçimler
onaylanmış üretim tasarımı değil, konfigüre edilebilen araştırma adaylarıdır.

### Durum ve sabit normalizasyon

Mevcut FeatureSpec/ObservationSchema genişletildi; ayrı bir ortam veya gözlem
soyutlaması kurulmadı. Seçilmiş özellikler sırayla birleştirilir. TOML'deki
`per_lane=true` grupları açık lane_ordering sırasıyla açılır; bireysel lane_id
seçimi de mümkündür. Tür, sonluluk, sınır, gerekli ölçüm, şema sürümü, şerit sırası
ve birim doğrulanır. Eksik veri sıfırlanmaz, değerler kırpılmaz veya sıralanmaz.

| Aday özellik | Ham birim | Boyut katkısı |
|---|---|---|
| vehicle_count, queue_length, waiting_seconds | vehicles / queue_unit / seconds | Her seçili şerit ve alan için 1 |
| current_target_green_phase | phase_id | Açık kategorilerin sayısı kadar one-hot |
| elapsed_phase_seconds | seconds | 1 |

Sekiz şerit × üç şerit alanı + dört yeşil kategori + bir süre = **29 yalnızca
sentetik örnek boyutu**. Kod boyutu özelliklerden hesaplar; 11 ve 6 boyutlu
seçimler de test edilir. Anlık current_signal_phase sarı/all-red olabilir;
one-hot için mevcut doğrulanmış hedef yeşil `current_target_green_phase` ayrı,
opsiyonel bir alan olarak önerildi. Talep veya anlık fazdan türetilmez. Bu alan
yoksa ve özellik seçiliyse hata verilir; üretim sağlayıcısı Meryem ile onaysızdır.

NormalizationSpec: identity x'i korur; scale x/scale; minmax
(x-minimum)/(maximum-minimum) uygular. Ölçekler ve min/max açıkça sağlanır,
sonlu/geçerli olmalıdır. FeatureSpec sınırları ham girdiyi; Box sınırları dönüşüm
sonrasını ifade eder. Birim dönüşümü veya fitted/online normalizasyon yoktur;
validasyon/final verisiyle parametre öğrenilmez. One-hot yalnızca identity kabul
eder. Sentetik 20/10/100 ölçekleri ve 0–60 süre aralığı fiziksel üretim limitleri
değildir. Ölçüm şeması `version`, işlenmiş durum `state_version` ile ayrı sürümlenir.

`schema.to_metadata()` boyut, genişletilmiş özellik sırası, şeritler, birimler,
ham sınırlar, kategoriler, dtype ve tüm sabit normalizasyon parametrelerini
içerir. Yeni P2 TOML'sinde state_version, birim ve normalizasyon tablosu açık
olmalıdır. Şema/ölçek/sıra değişirse durum sürümü de değiştirilmeli; gelecekteki
checkpoint yükleyicisi yalnızca boyutu değil tam metadata uyumunu kontrol etmeli.

### Eylem kodlama

`actions.py` içindeki ActionCodec mevcut AIConfig eşlemesini kullanır. Varsayılan
bildirilmiş öneri 0→0,1→3,2→6,3→9 ve confirmed=False olarak korunur. Ortamın
indeks/faz, availability ve geri bildirim doğrulaması bu tek noktayı kullanır.
Maskeler yalnızca adapterin geçerli indekslerinden üretilir; boolean dtype ve
boyut doğrulanır. Boş maske açıkça boş kümedir; eylem talebi hata verir, otomatik
ilerleme/uzatma/fallback yoktur. Requested ve applied bilgisi ayrı kalır;
deferred/rejected hemen uygulandı sayılmaz. Güvenlik veya sarı/all-red kontrolü
eklenmedi. Eylem sayısı ve eşleme metadata üzerinden alınabilir.

### Ağırlıklı ödül adayı

`rewards.py` içindeki CandidateWeightedReward eski calculate→float arayüzünü
korur; calculate_details ayrıca RewardEvaluation ve doğrulanan RewardTerm
kayıtlarını döndürür. Ortam ayrıntı desteği varsa yalnızca bir hesaplama yapar
ve `info.reward_breakdown` içinde ham bileşen, işaretli katkı, ağırlık, etkinlik,
birim, agregasyon ve ölçüm modunu taşır. SyntheticConstantReward aynen korunur.

`r = -alpha*waiting - beta*queue + gamma*throughput - delta*switching`.
Ağırlıklar sonlu ve negatif olmayan açık parametrelerdir; bu işaret seçimi
aday formüldür, optimal olduğuna dair bir sonuç yoktur. Her bileşenin enabled
bayrağı ayrıdır. Disabled alan okunmaz, raw_value=None ve katkı 0 olur; sıfır
ağırlıklı ama enabled bileşen ölçüm doğrulamasından muaf değildir.

| Bileşen | Aday ölçüm ve birim | Pencere / agregasyon |
|---|---|---|
| waiting | Şerit başına toplam bekleme artışı, seconds | cumulative fark veya interval değer; şerit sum/mean |
| queue | Karar sonu kuyruk, vehicles veya meters | snapshot; şerit sum/mean; zaman integrali değildir |
| throughput | Kavşak çıkış toplamı, vehicles | cumulative fark veya interval değer; total |
| switching | Doğrulanmış hedef değişimi, switches | applied/overridden geri bildirimiyle 0/1 gösterge |

Cumulative bekleme/throughput **sabit başlangıçtan itibaren gerçek monoton
sayaç** olmalıdır. Önceki değer çıkarılır; şerit başına düşüş, sayaç sıfırlama
veya origin değişimi hatadır. Ağdaki araçların birikmiş beklemelerini anlık
toplamak, araçlar ayrıldığında azalabileceğinden aynı tanım değildir ve bu moda
konulamaz. Interval ölçüm doğrudan o karar aralığının değeridir; ikinci kez fark
alınmaz. Bekleme birimi tekil araç ortalaması değil, tanımı açık bir şerit toplamı
olarak aday konfigürasyonda belirtilir. Yeni/önceki pencerelerin uçları simülasyon
saatleriyle hizalı olmalıdır; cumulative origin sabit, interval başlangıcı önceki
karar zamanı olmalıdır. Queue snapshot yalnızca yeni pencerenin sonuna bağlıdır.
Farklı karar aralıklarında queue cost zaman integrali gibi yorumlanmamalıdır.

Switching, önceki ve sonraki doğrulanmış hedef ile mevcut StepResult'ın applied
geri bildirimini karşılaştırır. Talep edilen ama ertelenen/reddedilen hedef
değişimi cezalandırılmaz. Geri bildirim ile doğrulanmış hedef çelişirse hata
verilir. Bu gösterge bir karar içindeki çoklu ara geçişleri sayamaz; böyle bir
ölçüm gerekirse simülasyon sözleşmesi genişletilmelidir. Feedback zaman damgası
ve tek kararın kaç uygulama içerdiği hâlâ ekip kararıdır.

### Yapılandırma ve AI-P3 sınırı

`candidate_config.py` bildirilen AIConfig'den ayrı, opt-in TOML okur; mevcut
eylem eşlemesini tekrar tanımlamaz. `configs/synthetic_candidate.toml` yalnızca
hayalî şerit/ölçek/katsayı içerir ve mock işaretlidir. Üretim lane_ordering henüz
onaylanmamışken sentetik isimler üretim etiketiyle yüklenemez. State/reward ham
ölçüm sürümü, birim ve sentetik etiketleri tutarlı olmalıdır. Tüm aday ayarları
JSON metadata olarak alınabilir; model veya checkpoint oluşturulmadı.

Gelecekte DQN girdi boyutunu schema.dimension veya observation_space.shape,
eylem sayısını action_space.n üzerinden almalı; info.valid_actions/action_mask,
observation_schema_version ve ölçüm şeması sürümünü kullanmalıdır. Reward
bileşenleri isteğe bağlı tanı verisidir. DQN, replay, ağ, eğitim veya backend bu
fazda uygulanmadı. Üretim gözlem/ödül seçimi, normalizasyon ölçekleri, birimler,
ölçüm pencereleri ve güvenlik semantiği ekip onayı bekler.
