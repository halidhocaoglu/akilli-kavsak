# Geçici simülasyon adapter sözleşmesi

Bu metin Meryem'in onayına sunulan tasarımdır. Üretim TraCI bağlantısı yoktur.
Meryem'in güvenlik katmanı ve ölçüm sistemi tamamlanmadan üretim adapteri
yazılmamalı; AI yalnızca izinli yeşil hedef talebi iletmelidir. Doğrudan SUMO
sinyal durumu veya fazı değiştiren bir çağrı bu AI modülünde yoktur.

## İşlemler

| İşlem | Önerilen davranış |
|---|---|
| initialize(scenario, seed) | Senaryo ve tohum seçimi, kaynakların hazırlanması |
| reset() | Seçilmiş senaryoyu/tohumu sıfırla, ilk yapılandırılmış gözlemi döndür |
| get_observation() | Son gözlemi oku; ölçüm eksikliği sıfır yerine None |
| get_valid_actions() | Geçerli DQN indeksleri; boş küme mümkün |
| request_action(index) | Konfigürasyondaki indeks→yeşil hedef eşlemesini kullan |
| request_target_phase(phase) | Yalnızca eşlemedeki hedefi güvenlik katmanına talep et |
| advance() | Simülasyonu anlaşılacak süre kadar ilerlet, StepResult döndür |
| close() | Süreci/bağlantıyı kapat ve kaynakları serbest bırak |

Gerçek advance süresi, reset'te ısınma uygulanması ve eşzamanlılık henüz
belirlenmedi. Mock advance yalnızca bir sonraki sentetik kareye geçer.
Mock yaşam döngüsü new→ready→running→terminated; reset ready/running/terminated
durumlarından running'e döner. close her durumdan kullanılabilir ve idempotenttir.
Kapandıktan sonra tekrar initialize edilmez. Üretim yaşam döngüsü onay bekler.

İlk öneri: 0→0, 1→3, 2→6, 3→9. Eşleme konfigürasyondadır ve onaysızdır.
Sarı/all-red hedef olarak kabul edilmez; gerçek geçişi güvenlik katmanı yönetir.
Gerçek geçerli eylemleri AI hesaplamaz. Boş kümede rastgele eylem seçilmez;
karar ertelenmesi/ilerletme davranışı ekipçe kesinleştirilmelidir.

PhaseRequest eylem indeksini ve hedefi taşır. ActionFeedback isteği, applied /
deferred / overridden / rejected durumunu, varsa uygulanan yeşil hedefi ve
gerekçeyi taşır. Anlık sinyal fazı ayrı Observation alanıdır: uygulanan yeşil
hedef ile geçiş sırasındaki anlık sarı/all-red faz aynı kavram değildir.
StepResult sonlanma, kesilme, neden ve mock işaretini taşır. Gerçek güvenlik
ihlali AdapterError alt türü/kodu ile görünür kılınmalı, başarıya çevrilmemeli;
tam hata kodları ve kurtarma sorumluluğu henüz belirlenmedi.

## Gözlem ve ölçümler

| Alan | Birim / doğrulanacak tanım |
|---|---|
| lanes[].lane_id | Gerçek SUMO kimliği; adlar ve sıra Meryem'den alınacak |
| vehicle_count | Tamsayı araç; şerit üzerindeki anlık mı, geçen mi? |
| queue_length | vehicles veya meters açıkça belirtilir; durma eşiği ve kuyruk tanımı onaysız |
| waiting_seconds | Saniye; anlık/toplam/birikimli ve araç→şerit agregasyonu onaysız |
| current_signal_phase | SUMO faz indeksi; geçiş fazlarını da içerebilir |
| current_target_green_phase | Opsiyonel doğrulanmış aktif yeşil hedef; talepten veya sarı/all-red indeksinden türetilmez; AI-P2 önerisi |
| elapsed_phase_seconds | Saniye; sayacın hangi değişimde sıfırlandığı doğrulanacak |
| throughput_vehicles | Opsiyonel tamsayı araç; ölçüm penceresi ve çıkış kesiti onaysız |
| simulation_time_seconds | SUMO başlangıcından itibaren saniye |
| measurement_window | Başlangıç/bitiş saniyesi ve is_warmup; aralık uçları onaysız |
| schema_version | Ölçüm tanımlarını da bağlayan ortak sürüm; gerçek sürüm onaysız |

Eksik ölçüm None'dır; sıfır trafik olarak yorumlanmaz. Üretim adapteri gerçek
şerit sayısı/sırasını ve ölçüm şemasını doğrulamalı. Observation yapısı özellik
vektörünü, normalizasyonu, ödülü veya boyutu belirlemez. Farklı birimler veya
tanımlar şema sürümü değişimi gerektirir. CSV kolonları henüz tanımlı değildir.

## Meryem'e teknik sorular

1. Sekiz giriş şeridinin tam SUMO kimlikleri ve kanonik sırası nedir?
2. Araç sayısı anlık hangi kesiti kapsıyor; kuyruk birimi, hız eşiği ve bekleme
   sayacı/agregasyonu nedir; throughput hangi pencere ve çıkışlarda ölçülüyor?
3. 0/3/6/9 yeşil hareket grupları ve 0→0,1→3,2→6,3→9 eşlemesi onaylı mı?
4. Karar aralığı ve SUMO adım süresi nedir; advance kaç adım ilerletecek?
5. Güvenlik katmanının talep/metot arayüzü nedir? Aynı yeşil talebi uzatır mı;
   minimum/maksimum yeşil, sarı/all-red süreleri ve geçişte karar davranışı nedir?
6. Geçerli eylemler nasıl bildirilecek? Talep ertelenir/override/reddedilirse
   istenen ve uygulanan hedef hangi zaman damgası ve gerekçe ile dönecek?
7. reset tüm simülasyonu yeniden başlatıyor mu; seed ve senaryo nasıl yükleniyor;
   süre sonu, erken bitiş, teleportun veya güvenlik hatasının sonlanma anlamı nedir?
8. Isınmada hangi kontrolcü çalışacak; ölçümler ne zaman sıfırlanacak; pencere
   aralıkları, kalan araçlar ve CSV kolon/birim/sürüm sözleşmesi nedir?
9. Python 3.11.18 ile SUMO/TraCI 1.29.0 ekip ortamında uyumlu mu; gerçek dosyalar
   ve mevcut sınırlı headless doğrulama komutu hangi dala ne zaman eklenecek?

## AI-P1 tüketim sınırı

Gymnasium ortamı yukarıdaki AI-P0 sözleşmesini değiştirmeden kullanır. Her reset
yeni adapter açar; bölüm sonu veya hata sonrası close çağırır. Üretim adapterinin
güvenli kapatma/yeniden başlatma davranışı ekipçe onaylanmalıdır. Advance sonrası
simülasyon saati okunur; ortam karar aralığı veya SUMO adım süresi uydurmaz.
Sarı/all-red geçişi ve minimum/maksimum yeşil kuralı uygulanmaz.

Boş geçerli eylem kümesinde ortam otomatik eylem seçmez veya kendiliğinden
ilerlemez. Geçiş sırasında bekle/ilerle davranışı ve güvenlik katmanının hangi
anda karar kabul ettiği hâlâ çözülmelidir. Isınma bayrağı info içinde korunur;
ısınma atlama, sayaç sıfırlama veya ödül biriktirme politikası belirlenmedi.
Mock senaryosunda sözleşme testleri geçmesi gerçek SUMO entegrasyonu anlamına
gelmez. Ayrıntılar [ortam mimarisinde](AI_ARCHITECTURE.md#ai-p1-ortam-temeli).

## AI-P2 için ek onaylar

Observation'a opsiyonel current_target_green_phase eklendi; eski adapter ve
P1 şemaları bu alanı kullanmadan çalışır. Seçilmiş one-hot veya switching adayı
bu bilgi yoksa hata verir. Meryem bu alanı geçiş boyunca hangi doğrulanmış
hedefle sağlayacağını; applied/overridden bildiriminin zamanını ve bir advance
içindeki olası çoklu uygulamaları onaylamalıdır.

Bekleme ve throughput gerçek monoton sayaç mı yoksa yalnızca karar aralığı
ölçümü mü? Ortak origin, sayaç resetleri, şerit sum/mean tanımı ve pencere uçları
hangi şema sürümüne bağlanacak? Anlık araç birikmiş bekleme toplamı monoton
sayaç sayılmamalı. Queue birimi, snapshot zamanı, eşik ve ısınmada sayaç yönetimi
de hâlâ onaysızdır. Adaylar bu farkları açık konfigürasyonla ayırır; üretim CSV
ve ölçüm tanımı yerine geçmez. Ayrıntılar [AI-P2 mimarisinde](AI_ARCHITECTURE.md#ai-p2-durum-eylem-ve-ödül-adayı).

## AI-P3 final gözlem ve devam maskesi gereksinimi

DQN için gerçek terminal ile yalnızca zaman sınırı nedeniyle truncated olan
geçiş ayrılmalıdır. Truncation sırasında bootstrap yapılabilmesi için doğru final
gözlem ve aynı final durumuna ait geçerli devam eylemleri gereklidir. Mevcut
ortamın bölüm sonunda maske boşaltması ve adapteri kapatması değiştirilmedi.
Boş bitiş maskesi DQN'e devam maskesi diye verilmez; böyle bir replay kaydı açık
hatayla reddedilir. Meryem ile bu maskenin kapatmadan önce nasıl raporlanacağı ve
başka kesilme nedenlerinde devam değerinin anlamlı olup olmadığı kararlaştırılmalı.

Replay kaynak etiketi step/final'i açık ister; otomatik reset gözlemi final gibi
kullanılmaz. DQN herhangi bir SUMO fazına doğrudan müdahale etmez. Replay'deki
eylem selected/requested indekstir; applied faz, override/defer gerekçeleri info
üzerinden ayrı taşınır ve ileride deney günlüğünde tutulmalıdır.

## AI-P4 tüketimi

AI eğitim factory'si her training/validation bölümü için ayrı TrafficSignalEnv
ister. Selected/requested indeks, applied indeks ve istenen/uygulanan yeşil
hedef JSONL adım günlüğünde ayrı kaydedilir. Ortam kaynakları bölüm/hata/interrupt
sonunda kapatılır; checkpoint simulator durumunu restore etmez.

Ortam kaynaklı yalnızca truncation için `continuation_action_mask` açık info
alanı gerekir; final gözlemle aynı duruma ait olmalı ve geçerli eylem içermelidir.
Mevcut ortam bunu sağlamıyorsa training hatayla durur. Trainer'ın aktif ortamda
koyduğu adım sınırında gerçek post-step maskesi kullanılabilir. Üretim sağlayıcı
ve güvenlik katmanının bu bilgiyi kapatmadan önce nasıl vereceği onaysızdır.
Gerçek SUMO, ısınma, advance süresi, şerit/ölçüm/ödül ve safety sözleşmeleri bu
teslimle tamamlanmış sayılmaz. [AI-P4 mimarisi](AI_ARCHITECTURE.md#ai-p4-eğitim-checkpoint-ve-deney-çıktıları).
