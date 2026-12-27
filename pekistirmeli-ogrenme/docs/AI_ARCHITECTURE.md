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

## AI-P3 standart DQN

AI-P3, P2 commit'i 2f547bf üzerine yalnızca AI dizininde kuruldu. Ağ, replay ve
ajan `rl_engine/dqn/` içinde bağımsız bileşenlerdir. Double/Dueling DQN, öncelikli
replay veya PPO yoktur. `config.py` içindeki validate_context_seed, ortamın
önceki seed kuralını aynı mesaj ve davranışla paylaşır; güvenlik/ödül/şema
seçimleri değiştirilmedi. Eğitim/validasyon listeleri hâlâ boş ve final 1,2,3
rezervi korunur. Mock test seed'leri gerçek deney seed kararı değildir.

### Ağ ve konfigürasyon

DQNAgent.from_env boyutları mevcut observation_space/schema ve action_space/
ActionCodec'den alır. Bağımsız constructor da aynı şema/codec'i ister. QNetwork
float32 Linear→ReLU katmanları ve doğrusal Q çıkışı kullanır; softmax yoktur.
Tek gözlem ve batch kabul eder; boyut, dtype, cihaz ve sonluluk doğrulanır.
Şema float64 ise ajan açıkça float32 modele dönüştürür, taşmayı reddeder.

| Parametre | Geçici aday |
|---|---|
| Gizli katmanlar / aktivasyon | 128,128 / ReLU |
| Optimizer / öğrenme oranı | Adam / 0.001 |
| Gamma | 0.99 |
| Batch / kapasite / başlangıç replay | 64 / 100000 / 1000 |
| Epsilon start / minimum | 1.0 / 0.05 |
| Epsilon schedule / adım | linear / 100000; bu seçim de onaysız araştırma adayı |
| Target hard update | Her 1000 optimizer adımı |
| Loss / delta | Huber / 1.0 |
| Gradient clip norm | 10.0 |
| Cihaz | CPU; açıkça MPS seçilebilir |

Tüm alanlar DQNConfig ile doğrulanır; batch<=minimum<=kapasite koşulu korunur.
Schedule ve decay_steps açık parametrelerdir. Linear ve exponential desteklenir;
her ikisi decay_steps sonunda minimuma ulaşır ve orada kalır. Exponential için
azalan minimum pozitif olmalı; sabit sıfır schedule mümkündür. Bu değerlerin
trafik için optimize olduğuna dair herhangi bir iddia yoktur.

Online/target ilk anda eşit ama ayrı storage'a sahiptir. Target eval modunda,
requires_grad=False ve Adam parametrelerinin dışındadır. Hard sync yalnızca
başarılı optimizer sayacına bağlıdır; eylem sayısı bu sayacı ilerletmez.

### Replay ve eylem seçimi

ReplayBuffer sabit kapasiteli ring/list kullanır; en eski kaydı siler. Veri
gözlem, seçilmiş eylem indeksi, reward, next observation, terminated, truncated,
iki action mask ve son gözlemin kaynağını içerir. Alanlar doğrulanıp kopyalanır;
örnekler ve state snapshot'ları iç storage'ı değiştiremez. Uniform minibatch
örneklemesi yerel RNG ile ve replacement olmadan yapılır; her sample için tüm
buffer kopyalanmaz. Yetersiz replay/sampling açık ReplayError üretir.

ActionCodec maskeleri tekrar kullanılır. Keşif yalnızca geçerli indekslerden
örnekler; greedy geçersiz Q değerlerini maksimumdan çıkarır. Boş maske hata
verir, rastgele fallback yoktur. Başarılı `select_action(explore=True)` tam bir
decision_steps artışı yapar; epsilon seçimden önceki sayaçla hesaplanır. Optimize
ve remember schedule'ı ilerletmez. `predict` / explore=False RNG, replay,
optimizer, ağ modları, gradyan veya sayaç değiştirmez; eşit Q'da ilk geçerli indeks
seçilir. Validation/evaluation bağlamları remember/optimize/keşfe kapalıdır.

Replay eylemi selected/requested indekstir. Ortamın requested/applied faz ve
override/defer bilgileri info sözleşmesinde ayrıca kalır; applied target replay
eyleminin yerine konulmaz. remember'ın requested_action_index kontrolü bu
eşleşmeyi doğrulayabilir. AI-P4 bu tanı bilgilerini deney günlüğüne bağlamalıdır.

### Bellman hedefi ve sayısal kontroller

`y = r + gamma * (1-terminated) * max_valid_a Q_target(s_next,a)`.
Bu **standart DQN** maksimumudur; online ağ ile next argmax seçilmez. Online
Q(s,selected_action) gather ile alınır. Target hesabı no_grad altında yapılır;
gerçek terminal satırlarda target forward ve masked max hiç çağrılmaz. Terminal
maskesi boş olabilir. Gamma=0 için de hedef hesabında next maximum gereksizdir.

Truncated bayrağı bootstrap'ı tek başına kapatmaz. Replay non-terminal tüm
geçişlerde, truncated dahil, geçerli next mask ister. Biten bölüm next observation
kaynağı `final`; devam eden adım `step` olmalıdır. `reset`/auto-reset kaynağı ve
eksik devam maskesi reddedilir; reward-only hedefe sessiz düşüş yapılmaz. Çağıran
doğru final verisini sağlamalıdır; ndarray değerlerinden tek başına provenance
ispatlanamaz. Mevcut ortamın bitiş action_mask=() davranışı korunmuştur. Bu maskeyi
truncation devam maskesi diye kullanmak hata verir. Üretim adapterinden final
devam eylemlerini kapatılmadan almak veya açık wrapper final_observation bilgisini
kullanmak AI-P4 entegrasyon gereksinimidir; güvenli eylem uydurulmadı.

Minibatch için Huber loss, Adam ve global L2 gradient clipping uygulanır. Hedef,
Q, loss, gradyan, parametre ve Adam state sonluluğu denetlenir. Backward/clip
hatasında gradyanlar temizlenir; optimizer çalıştırılmaz. Optimizer sırasında
veya sonrasında hata/non-finite durumunda ajan fail-stop olur; devam etmek için
yeniden kurma/ileride checkpoint restore gerekir. Sessiz rollback yapılmaz.
OptimizationMetrics loss, epsilon, seçilmiş Q ve hedef min/mean/max, clip öncesi/
sonrası norm, update sayısı, sync durumu, batch/replay boyutunu döndürür.

### Cihaz, tekrar üretilebilirlik ve AI-P4 sınırı

PyTorch 2.16.0 cp311/macOS ARM64 wheel'i dry-run sonrası mevcut .venv içine
kuruldu. NumPy 2.4.6 ve Python 3.11.18 korunarak gerçek NumPy↔Tensor, CPU ileri/
geri ve MPS ileri/geri işlemleri çalıştırıldı. torch.version.cuda=None; CUDA
paketi kurulmadı. CPU varsayılandır. Açık MPS isteği kullanılabilir değilse hata
verilir; CPU'ya sessiz dönüş yoktur. MPS ajan optimizer adımı da test edildi.

Ağ CPU üzerinde kontrollü seed ile kurulur ve çağıranın CPU Torch RNG'si geri
yüklenir. MPS/CUDA RNG'si seed edilmez. Exploration ve replay ayrı NumPy RNG
akışları kullanır. CPU initializer'ın fork_rng bölümü eşzamanlı constructor'lar
için thread-safety garantisi değildir; çoklu worker düzeni AI-P4 tasarımıdır.
Sürümler/cihazlar arasında bit düzeyinde eşitlik iddiası yoktur; MPS hızlandırması
zorunlu değildir. Testlerin çoğu CPU'dadır ve cihaz özel iki test MPS'i doğrular.

Bu Codex ortamında PyTorch ARM64 oneDNN/Xbyak importu sandbox içinde abort etti;
aynı wheel sandbox dışında CPU/MPS ile geçti. Çözüm paket downgrade veya sistem
ayar değişikliği değil, izinli test çalıştırma koşuluydu. Bu sınırlama raporlandı.

`agent.state_dict()` online/target/optimizer, replay ve RNG durumları, counters,
seed/context, konfigürasyon, schema/action metadata ve sürümlerin izole CPU
kopyalarını verir. Gerçek checkpoint dosyası, restore/yükleme akışı veya servis
uygulanmadı. Tam bölüm döngüsü, warm-up politikası, final-observation/continuation
mask taşıma, deney loglama, checkpoint yaşam döngüsü, validation planı ve pahalı
eğitim AI-P4'e bırakılmıştır. Üretim SUMO/ölçüm/güvenlik sözleşmeleri hâlâ açıktır.

Kaynaklar: [PyTorch kurulum](https://pytorch.org/get-started/locally/),
[PyTorch 2.16 MPS](https://docs.pytorch.org/docs/2.16/notes/mps.html),
[HuberLoss](https://docs.pytorch.org/docs/2.16/generated/torch.nn.HuberLoss.html),
[gradient clipping](https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.clip_grad_norm_.html).

## AI-P4 eğitim, checkpoint ve deney çıktıları

`training/config.py` ayrı eğitim TOML'sini mevcut AIConfig, araştırma adayı ve
DQNConfig ile birleştirir. Eski dosyalar/constructor'lar korunur. Senaryo/seed
çiftleri konfigürasyon sırasındaki Kartezyen çarpımdır; bölüm n için
`training_pairs[(n-1) % len(training_pairs)]` seçilir. Tamamlanan bölüm/schedule
imleci checkpoint'e yazılır. Eğitim ve validasyon seed'leri ayrık ve boş olmayan
kümelerdir; ayrılmış değerlendirme seed'leri 1/2/3 reddedilir. Örnek TOML yalnızca
100/101 ve 200 kullanır; üretim varsayılanı veya hiperparametre önerisi değildir.

`Trainer(setup, environment_factory)` her bölüm için yeni TrafficSignalEnv ister.
Factory imzası `(scenario, seed, context)`; dönen ortamın şema, eşleme, AIConfig,
bağlam ve sentetik etiketi doğrulanır. Factory dönüşten önce hata verirse kendi
kısmi kaynaklarını kapatmalıdır. Dönen ortam `with` ile başarı/hata/interrupt
sonunda kapatılır. Tek süreç/tek eğitim worker'ı desteklenir; global RNG'lerin
korunması nedeniyle aynı süreçte eşzamanlı trainer desteklenmez.

Her adım maskeli epsilon-greedy seçim, mevcut `step`, selected/requested indeksle
replay insertion ve gerekiyorsa mevcut DQN `optimize` çağrısını yapar. Warm-up
replay boyutuyla ölçülür; optimizer, warm-up sonrası global ortam adımının
`optimize_every_steps` ile tam bölündüğü adımlarda çalışır. Target güncelleme
periyodu DQN'deki optimizer-adımı semantiğini korur. Epsilon yalnızca başarılı
exploration seçimiyle ilerler. Bölüm/global adım sınırı ve toplam bölüm hedefi
ayrıdır. `run(episode_budget=N)` bu çağrıyı N tamamlanmış bölümden sonra keser;
toplam hedefleri değiştirmez ve uyumlu resume sağlar.

Gerçek terminal ve truncation ayrı tutulur. Trainer'ın aktif ortamda koyduğu
adım sınırı, o adımda dönen gerçek gözlem ve geçerli maskeyle truncation üretir.
Ortamın kendi `truncated=True, terminated=False` sonucu açık
`info["continuation_action_mask"]` gerektirir; boş bitiş maskesi veya reset
gözlemi ikame edilmez. Mevcut TrafficSignalEnv bu alanı üretmediği için kendi
zaman sınırında training açık hata verir. Üretimde final gözlemle aynı duruma
ait devam maskesinin güvenlik katmanından sağlanması hâlâ onay bekler.
Auto-reset işareti/final alanları varsa `final_observation` ve `final_info`
zorunludur; bildirimsiz reset yapan wrapper bu factory sözleşmesine uymaz.

### Validasyon ve en iyi model

`Trainer.validate()` yalnızca validation çiftleriyle ayrı ortamlar kurar.
Maskeli deterministik `predict` kullanır; replay, optimizer, epsilon, eğitim
sayaçları ve ajan RNG'lerini değiştirmez. Online/target execution modları ve
Python/NumPy/Torch CPU/MPS global RNG durumları hata dahil geri yüklenir.
Ortamdaki seed ile reset, üretim adapterinin kendi yerel RNG'sini deterministik
kurma sorumluluğunu kaldırmaz. Yalnızca `mean_reward` veya `mean_length`, açık
`maximize/minimize` yönü ve kesin iyileşme ile seçim yapılır. Sentetik ödül ve
uzunluk trafik başarısı anlamına gelmez. Final seed'leri seçimde kullanılmaz.

### Checkpoint biçimi, güvenlik ve resume

`training/checkpoint.py`: `AKAI-P4` sihirli başlık, sürüm 1, artifact türü,
payload boyutu ve SHA-256; ardından restricted Torch tensor/primitif ağacı.
NumPy dizileri dtype/shape ve uint8 tensor olarak kodlanır; replay sütunlu
saklanır. `.aktrain` online/target/Adam/replay, sampling/exploration ve global
RNG'ler, epsilon sayaçları, tamamlanan bölüm/schedule/validasyon/en iyi model
durumu, tam ayarlar, şema/normalizasyon/eylem/ödül metadata'sı, yazılım sürümleri,
UTC zamanı ve erişilebildiğinde Git commit/dirty bilgisini içerir.

`.akmodel` yalnızca çıkarım ağı ağırlıkları, mimari/şema/eylem/ödül/sürüm ve
seçim/validasyon/provenance metadata'sıdır; optimizer/replay içermez.
`load_inference(path, setup)` doğrulanmış, eval modunda ve gradyanı kapalı
QNetwork ile validasyon metadata'sını döndürür. Bu yerel yardımcı backend
servisi, maske uygulayan uçtan uca API veya üretim model kaydı değildir.

Yazım aynı dizindeki geçici dosyaya yapılır, fsync ve atomic create-only hard
link ile yayımlanır; var olan artifact değiştirilmez. Yüklemede boyut (512 MiB),
başlık/sürüm/tür, checksum ve ZIP kaynak sınırları denetlenir. Yalnızca
`torch.load(..., weights_only=True, map_location="cpu")` kullanılır; genel
pickle veya legacy yükleme fallback'i yoktur. Tam config/şema/normalizasyon/
eşleme/sürüm, ağırlık isim/shape/dtype/sonluluk, Adam moment/sayaç, replay,
RNG ve bölüm/model seçimi tutarlılığı yeni ajan üzerinde doğrulanır; geçersiz
yüklemede canlı trainer durumu değiştirilmez. Checksum kimlik doğrulamaz.
Yalnızca kaynağı bilinen yerel artifact'lar kullanılmalı; kaynak sınırları
düşmanca girdilere karşı tam bellek/CPU güvenlik garantisi değildir.

Resume yalnızca başarılı tamamlanmış bölüm sınırındadır; validation/model seçimi
sonrası kaydedilir. Başarısız/yarım bölümden checkpoint çıkarılmaz; önceki sınır
kullanılır. Simulator process, soket veya bölüm içi durum kaydedilmez. Yeni çıktı
dizini gerekir; yalnızca deney kimliği/çıktı yolu/resume yolu ve açık cihaz
eşlemesi değişebilir. Diğer ayarlar ve kayıtlı dependency sürümleri aynı olmalı.
Bu sınırlı CPU fixture'ında kesintisiz 4 bölüm ile 2+2 resume float32 durumları
bit eşit test edilir (`rtol=0, atol=0`); genel CPU sözleşmesi aynı yazılım ve
deterministik factory için `rtol=1e-6, atol=1e-7` sınırında kontrol edilmelidir.
Farklı yazılım, donanım veya CPU/MPS arasında bit eşitlik iddiası yoktur. MPS
açık seçilir; kullanılamıyorsa sessiz CPU fallback yapılmaz.

### Günlükler ve çıktı sahipliği

`run.json` tam ayarlar, Git/sürümler, UTC başlangıcı ve sentetik etiket;
`events.jsonl` frekanslı step/episode/validation/best/checkpoint/completed veya
failed/interrupted kayıtları; `summary.json` son sayaçlar ve artifact yolları;
`best.json` seçimin ölçüt/yön/değer ve validation kaydıdır. Step kayıtları loss,
epsilon, Q/hedef ve gradient istatistiklerini, selected/applied indeksleri ve
istenen/uygulanan yeşil hedefleri ayırır. Ölçülmeyen trafik metrikleri üretilmez.
Yeni deney dizini exclusive oluşturulur; resume dahil mevcut dizin reddedilir.
Git içindeki ignored olmayan çıktı yolu reddedilir; AI results/checkpoints ve
artifact uzantıları yerel ignore kapsamındadır. Sunucu/depolama/dashboard yoktur.

Kaynaklar: [Torch restricted serialization](https://docs.pytorch.org/docs/2.16/notes/serialization.html),
[tekrar üretilebilirlik sınırları](https://docs.pytorch.org/docs/2.16/notes/randomness.html).
