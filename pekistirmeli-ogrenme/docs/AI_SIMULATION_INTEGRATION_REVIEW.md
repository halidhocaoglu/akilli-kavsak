# Simülasyon–AI entegrasyon öncesi teknik inceleme

28.12.2026. **Salt okunur inceleme tamamlandı; canlı/pilot AI-P5 entegrasyonu
henüz hazır değildir.** Bu belge sözleşme boşluklarını kaydeder; adapter,
güvenlik katmanı veya üretim state/reward tasarımı uygulamaz.

## İncelenen sürümler ve yöntem

- Depo: `halidhocaoglu/akilli-kavsak`.
- Mevcut AI dalı: `ozellik/yapay-zeka`; değişmeyen HEAD:
  `0c945e478aecf6e8406663aeae4360c328d9cdd4`.
- Fetch edilen simülasyon dalı: `origin/ozellik/simulasyon`; incelenen tam commit:
  **`a0725cee63ff32b45ea9ded132d036082630da63`**.
- Fetch sonrası tüm simülasyon okumaları bu sabit hash üzerinden `git show` ve
  `git ls-tree` ile yapıldı. Python dosyaları yalnızca okundu/AST ile ayrıştırıldı;
  dokuz route/config çifti ve ağ XML'i bellekte incelendi. Script import/çalıştırma,
  SUMO deneyi, senaryo üretimi, dependency kurulumu veya AI test çalıştırması yoktur.
- Simülasyon commit'i `d2d5277` üzerindedir ve AI-P4 kopyasını içerir. Bu eski AI
  kopyası değil, mevcut AI HEAD'indeki AI-P4.1 arayüzleri karşılaştırma temelidir.
  Dal değişimi, merge/cherry-pick/rebase, kaynak kopyalama, commit veya push yapılmadı.

Sabit kaynak bağlantıları: [simülasyon ağacı](https://github.com/halidhocaoglu/akilli-kavsak/tree/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon),
[S1 config](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/config.py),
[S2 Simulation](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/simulation.py),
[S3 measurement](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/measurement.py),
[S4 run_experiment](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/run_experiment.py),
[S5 generator](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/generate_scenarios.py),
[S6 demand](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/demand.json),
[S7 derlenmiş ağ](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/ag/intersection.net.xml),
[S8 README](https://github.com/halidhocaoglu/akilli-kavsak/blob/a0725cee63ff32b45ea9ded132d036082630da63/simulasyon/README.md).
Aşağıdaki S1–S8 satırları bu commit'e aittir; linkler değişen branch ucuna dayanmaz.

## Gerçekte bulunan bileşenler

`simulasyon/` altında **34 dosya** vardır:

| Grup | Dosyalar / işlev |
|---|---|
| Python, 7 dosya | `__init__.py`, `config.py`, `simulation.py`, `measurement.py`, `generate_scenarios.py`, `run_experiment.py`, `check_connection.py` |
| Ağ, 6 dosya | `ag/intersection.{nod.xml,edg.xml,con.xml,tll.xml,net.xml,netccfg}` |
| Senaryo, 18 dosya | `{low,medium,high}_s{1,2,3}.{rou.xml,sumocfg}` |
| Diğer, 3 dosya | `README.md`, `demand.json`, `requirements.txt` |

README'nin komutları: ağ için `netconvert -c ...netccfg`; Python girişleri
`-m simulasyon.generate_scenarios`, `-m simulasyon.check_connection`,
`-m simulasyon.run_experiment`; GUI için `sumo-gui -c ...sumocfg`.
**Hiçbiri bu incelemede çalıştırılmadı.** Experiment runner'ın kontrolcüsü
`temporary_static` etiketlidir. README 56–61, Fixed-Time sonucu sayılmaması
gerektiğini ve safety/Fixed-Time/Rule-Based/otomatik testlerin henüz yapılmadığını
açıkça belirtir. Simülasyon ağacında bunları sağlayan başka modül yoktur.
Yerelde tamamlanmış ama push edilmemiş işlerin varlığı bu incelemeden anlaşılamaz.

## Ağ, fazlar ve zaman

Tek dört kollu kavşak; dört giriş yolu `north_in/east_in/south_in/west_in`,
dört çıkış yolu `*_out`. Her yönde iki şerit bulunur: `_0` düz+sağ, `_1` yalnız
sol; 12 izinli hareket, U dönüşü bağlantısı yoktur. Kaynak düğümlerde kollar
merkezden 500 m uzaktadır; derlenmiş giriş şeritleri 489.60 m ve 13.89 m/s'dir.
Gerçek TLS kimliği **`center`**, program `0`, tür `static`, offset `0`.
AI `configs/ai_p0.toml:5` içindeki **`merkez` farklıdır**; bu dosya eski ekip
bildirimidir ve bu incelemede değiştirilmedi.

S1:13–19 ile S7:113'ün `incLanes` sırası birebir aynıdır; ağdaki sekiz giriş
şeridi de doğrulandı. Kanonik sıra, XML edge'lerinin alfabetik sırası değildir:

```text
north_in_0, north_in_1, east_in_0, east_in_1,
south_in_0, south_in_1, west_in_0, west_in_1
```

| AI eylemi | Yeşil indeks / hareket | Yeşil süre | Sarı indeks / süre | Tüm-kırmızı indeks / süre |
|---|---|---|---|---|
| 0 | 0 — kuzey/güney düz+sağ | 30 s | 1 / 3 s | 2 / 2 s |
| 1 | 3 — kuzey/güney sol | 10 s | 4 / 3 s | 5 / 2 s |
| 2 | 6 — doğu/batı düz+sağ | 30 s | 7 / 3 s | 8 / 2 s |
| 3 | 9 — doğu/batı sol | 10 s | 10 / 3 s | 11 / 2 s |

`intersection.tll.xml` ile derlenmiş `net.xml:98–110` fazları/süreleri aynı;
linkIndex→hareket eşlemesi de tabloyu destekler. **0/3/6/9 eşlemesi yapısal
olarak uyumlu**, fakat runtime safety sözleşmesi bu eşitlikten çıkmaz.

| Takım önerisi | Bu commit'teki gerçek durum |
|---|---|
| Düz yeşil min 10 / max 60 s | Yalnızca geçici sabit 30 s; min/max denetimi yok |
| Sol yeşil min 5 / max 30 s | Yalnızca geçici sabit 10 s; min/max denetimi yok |
| Max-red müdahalesi 180 s | Sayaç/eşik/müdahale kodu yok |
| Ortak Fixed-Time 300 s warm-up | `warmup_s=300` ve ölçüm dışlama var; ortak FT kontrolcüsü/handoff yok |

Dokuz config'in hepsinde begin=0, end=3900, seed=1/2/3 ve
`time-to-teleport=-1`. Demand 300 s warm-up + 3600 s ölçüm bildirir.
`Simulation.step()` bir `simulationStep()` çağrısı yapar ve docstring bunu 1 s
diye tanımlar; config/generator açık `step-length` yazmaz. Fiilî adım uzunluğu
bu incelemede ölçülmedi. RL karar aralığı ayrıca tanımlı değildir. Runner
`second` döngü sayacını saniye kabul eder; farklı step-length ile aynı ölçüm
penceresinin korunacağı varsayılmamalıdır. Adapter gerçek `sim_time_s` farkını
kullanmalı; adım/karar süresi ve discount/ödül penceresi birlikte kararlaştırılmalıdır.

## Arayüz uyumluluk matrisi

AI referansları: [SimulationAdapter/Observation/StepResult](../rl_engine/adapters/contract.py),
[TrafficSignalEnv](../rl_engine/environment/traffic.py),
[training/validation](../rl_engine/training/runner.py),
[ödül](../rl_engine/rewards.py).

| İşlem/veri | Simülasyonun mevcut davranışı | AI beklentisi / uyumluluk |
|---|---|---|
| Kurulum/reset | `Simulation(scenario,seed)` dosya adını sabitler; start süreç açar; reset stop+start ile aynı config'e döner (S2:16–62). | Adapter initialize(scenario,seed)+reset ayrımı ve her bölümde yeni sahiplik gerekir. Yeniden kullanımın runtime testi yok. |
| TraCI sahipliği | `label=sim_{id(self)}`, `self.connection`; başlatmada `sumo`/`sumo-gui` PATH'ten seçilir. | Etiketli bağlantı temel olarak uygun. AI adapter tek sahibi olmalı; model sınıfı doğrudan TraCI'ye müdahale etmemeli. |
| İlerletme | Parametresiz step, yeni JSON state; zaman `getTime()` (S2:47–51,72). | advance→StepResult; sabit/olay tabanlı karar sınırı ve aradaki tüm mikro-adım ölçümleri sözleşmesi eksik. |
| Faz talebi | Request/setter/safety API yok; statik program kendisi ilerler. | request_action/request_target_phase, PhaseRequest ve ActionFeedback sağlanamıyor. |
| Maske/geri bildirim | get_valid_actions, requested/applied/overridden/reason yok. | Eğitim ve greedy inference doğrulanmış, karar anına ait maskeye ihtiyaç duyar; geçişte boş maskeyle karar vermez. |
| State | JSON `schema_version=1.0`, sim_time_s, phase_index/type/elapsed_s, lane sözlüğü. | LaneMeasurement/Observation'a açık dönüşüm; schema/units/window/is_mock=False ve context metadata bağlanmalı. JSON doğrudan AI vektörü değildir. |
| Bitiş | State'te done/terminated/truncated/reason yok; runner 3900 kez step çağırır. | Gerçek terminal, harici horizon ve hata ayrı olaylar olmalı. SUMO'nun kendiliğinden doğru RL bitişi sağlayacağı varsayılmaz. |
| Final/continuation | get_state var; atomik final StepResult ve devam maskesi yok. | Reset gözlemi final yerine geçemez. AI ortamı done'da maskeyi boşaltıp bağlantıyı kapatır; yalnız truncation'da doğru devam maskesi kapatmadan önce yakalanmalı. |
| Cleanup/hata | stop kapalıysa no-op; close hatasında handle korunur. start içinde başarısız açılış/get_state için cleanup guard yok. S4 ve check_connection.py start'ı try/finally'dan önce çağırır. | Kısmi başlangıç dahil deterministik cleanup ve asıl hatayı koruma gerekir; bağlantı/get_state arası hata yolu doğrulanmalı. |

Mandatory sarı/tüm-kırmızı geçişte hangi isteğin erteleneceği, hangi hedefin
aktif sayılacağı ve bir sonraki karar zamanı açıklanmalıdır. AI'de beşinci/no-op
eylem, rastgele mask veya doğrudan `setPhase` ile geçiş atlama önerilmez.
Güvenlik kurallarını simülasyon sağlar; AI adapter sadece onaylı protokolü tüketir.

## State ve ödül/ölçüm semantiği

| Simülasyon ölçümü | Gerçek anlam / AI'ye bağlama sınırı |
|---|---|
| `vehicle_count` | `lane.getLastStepVehicleNumber`: son adımdaki şerit araç sayısı; araç birimi, giriş/throughput sayacı değil. |
| `queue_length` | `getLastStepHaltingNumber`: hız <0.1 m/s olan araç sayısı; metre değil. Sıra LANE_IDS ile sabitlenmiş. |
| `waiting_time_s` | `lane.getWaitingTime`; README anlık değer olduğunu açıklar. Şeritteki mevcut araçların bekleme toplamıdır; bölüm boyunca monoton sayaç değildir. Araçlar ayrılınca düşebilir. |
| `phase_index` | Gerçek anlık program fazı; 1/2 vb. geçiş fazları da gelebilir. |
| `phase_elapsed_s` | `getSpentDuration`: **mevcut fazın** geçen süresi. Sarı/all-red'de önceki yeşilin veya doğrulanmış hedef yeşilin süresi değildir. |
| Uygulanan yeşil hedef | Yeşilde indeks gözlenebilir; geçiş boyunca doğrulanmış `current_target_green_phase` alanı yok. İstenen hedeften türetilmemeli. |
| `arrived_count()` | Son simülasyon adımında hedefe varıp ağdan çıkan araç sayısı; state içinde değil. Kavşağın merkezini geçme sayısıyla aynı kesit olduğu varsayılmaz. |
| `pending_count()` | Eklenmeyi bekleyen araç ID'lerinin sayısı; ağ içindeki tamamlanmamış araç sayısı değil. |

Waiting ve kuyruk API tanımları [SUMO lane retrieval belgesiyle](https://eclipse.dev/sumo/docs/TraCI/Lane_Value_Retrieval.html)
karşılaştırıldı; arrival/pending/spent-duration tanımları kurulu TraCI 1.29.0
kaynak docstring'lerinden de okundu. Bu API incelemesi Simulation runtime testi değildir.

AI'nin sentetik dosyası üç şerit özelliği + hedef yeşil one-hot + faz süresiyle
29 boyut üretir; **29 üretim kararı değildir**. Gerçek sıra/adlar, `center`, raw
schema 1.0→Observation eşlemesi, state sürümü, birimler ve fiziksel
bound/normalizasyon parametreleri ayrı üretim konfigürasyonunda onaylanmalıdır.
Sentetik maksimum/ölçekler ve is_synthetic=True gerçek adaptere taşınamaz.
AI candidate yükleyicisi zaten production lane_ordering onayı ister.

Ödül açısından doğrudan tak-çalıştır uyumu yoktur:

- Waiting: AI cumulative modu ortak origin ve düşmeyen sayaç ister; mevcut
  anlık waiting toplamı buna uymaz. Aynı değeri interval diye etiketlemek de
  birden fazla kararda aynı beklemeyi tekrar sayabilir. State'te hangi bekleme
  özelliğinin, reward'da hangi interval/cumulative ölçünün kullanılacağı kararlaştırılmalı.
- Queue: vehicles/snapshot birimleri uyumludur; örnekleme anı ve sekiz şerit
  sum/mean tercihi hâlâ aday konfigürasyon kararıdır.
- Throughput: AI Observation'da alan var; Simulation state'te yok. Çok sayıda
  simulationStep içeren bir RL advance'da yalnız son arrived_count okunursa ara
  adımlar kaybolur. Onaylı karar penceresinde toplama ve origin/reset gerekir.
- Switching: AI applied-target değişimini ister. Ham fazın sarı/all-red'e
  geçmesi veya requested hedef bunun yerine sayılamaz; uygulama olayları ve
  bir karar aralığındaki olası çoklu değişikliklerin anlamı tanımlanmalıdır.
- MeasurementWindow, warm-up bayrağı, birim/sayaç origin metadata'sı mevcut JSON'da
  yoktur. Reward katsayıları bu incelemede seçilmedi/değiştirilmedi.

### CSV ve warm-up

S4:19–45, `second > 300` için her step toplam şerit kuyruğunu örnekler ve
arrivals toplar. S3:13–23, tripinfo'da planlanan kalkışı `depart-departDelay`
(undeparted için `end_s-departDelay`) ile hesaplayıp >=300 olanları seçer.
Waiting ölçütü bu araç kohortuna; queue/throughput zaman penceresine dayanır:
aynı araç kümesi değildir. Bu tasarım otomatik olarak yanlış değildir, ancak
karşılaştırma protokolü ve uç noktaları açıkça kabul edilmelidir.

S2:36–41 unfinished/undeparted tripinfo çıktısını ister. Bu olumlu bir temeldir;
fakat S3 tuples'a sadece waiting/entry koyar, bitiş statüsünü kaybeder. CSV'de
ağda kalanların ayrı sayısı, phase-change, safety violation veya override sayısı
yoktur. Pending bunların yerine geçmez. Undeparted planned-time hesabı ve
waitingTime'ın gözlem sonundaki sansürlenmesi, gerçek 1.29.0 XML örnekleriyle
doğrulanmalıdır; bu incelemede böyle çıktı üretilmedi. [TripInfo tanımları](https://eclipse.dev/sumo/docs/Simulation/Output/TripInfo.html).

Tam CSV sütunları:

```text
controller, scenario, seed, vehicle_count, avg_waiting_time_s,
avg_total_waiting_time_s, p95_total_waiting_time_s, max_total_waiting_time_s,
avg_queue_length, max_queue_length, throughput, not_entered_count
```

`vehicle_count=len(trips)` seçilmiş kohort büyüklüğüdür; throughput değildir.
Toplam bekleme waiting+entry; p95 en yakın sıra yöntemidir. Queue zaman
ortalaması sekiz şeritteki toplamın ortalamasıdır. Boş trips/queue için summarize
koruması yoktur; erken/boş koşuların davranışı tanımlanmalıdır. Runner tüm satırları
`sonuclar/results.csv` dosyasına `w` ile yazar: sonraki koşu önceki dosyayı değiştirir.
Run ID, kod/ağ/talep sürümü, ölçüm tanımı ve kontrolcü ayarları CSV'de yoktur.
Bu taslak CSV bilimsel final karşılaştırma veya onaylı Fixed-Time sonucu değildir.

## Senaryolar ve seed ayrımı

Talep varsayımsaldır. Oranlar sağ/düz/sol = %20/%60/%20; her giriş kolu için
araç/saat aşağıdadır. Generator üstel aralıklar ve dönüş için ayrı origin bazlı
`random.Random(f"{scenario}-{origin}-{seed}")` kullanır. Seed .sumocfg içine de
yazılır. Varsayılan passenger `car`, departLane=best, departSpeed=max seçilmiştir.

| Senaryo | Kuzey/güney, ayrı ayrı | Doğu/batı, ayrı ayrı | XML araç sayısı s1 / s2 / s3 |
|---|---|---|---|
| low | 250/h | 180/h | 957 / 956 / 940 |
| medium | 500/h | 350/h | 1962 / 1863 / 1831 |
| high | 750/h | 550/h | 2790 / 2837 / 2793 |

Bu sayılar dokuz route XML'indeki **planlanan araç kayıtlarıdır**, çalıştırılmış
trafik/başarı sonucu değildir. Statik kontrolde ID'ler benzersiz, depart sırası
artan, tüm rotalar ağın 12 izinli bağlantı çiftinden ve config referansları mevcuttur.

Çekirdek `generate_vehicles` seed parametresini 1/2/3 ile sınırlandırmaz; yeni
seed'lerle üretim algoritmik olarak mümkündür, burada denenmedi. Ancak S5 main
yalnız demand.test_seeds=[1,2,3] üzerinde üretir; S4 CLI choices da yalnız bunlardır.
Mevcut Simulation(scenario,seed) sadece önceden üretilmiş dosyayı açar; 100/200
dosyaları bu commit'te yoktur. SUMO seed'ini değiştirmek sabit XML talebini yeniden
üretmez; talep ve SUMO seed'i birlikte sürümlenmelidir.

Eğitim 100–199, validation 200–219; pilot 100–109 / 200–204 **takım önerileridir**.
AI kodu belirli aralığı sabitlemez; yapılandırılmış ayrık listeleri ve ayrılmış
1/2/3 yasağını uygular. Sentetik config yalnız train 100/101, validation 200
kullanır. Production protokol, ayrı üretim listeleri ve manifest'ler gerekir;
eğitim açmak için test_seeds'i değiştirmek veya final dosyalarını tekrar kullanmak
doğru ayrım sağlamaz. Bu incelemede yeni senaryo üretilmedi.

## Öncelikli entegrasyon boşlukları

**2 Critical, 5 High, 2 Medium, 0 Low** bulgu/karar kalemi. Bunlar bu commit'teki
entegrasyon boşluklarıdır; çalıştırılarak bulunmuş simülasyon kusurları değildir.
“Engel” canlı/pilot AI-P5 kabulünü ifade eder; salt adapter tasarımını yasaklamaz.

| ID / seviye | Kanıt ve mevcut durum → AI beklentisi | Gerekli karar/değişiklik; sahip | AI-P5 engeli |
|---|---|---|---|
| C1 Critical | S1:22–27, S2:64–87, S8:54–61: mapping ve statik faz var; talep/safety/mask/applied feedback yok. AI ActionFeedback ve geçerli karar maskesi bekliyor. | Minimum/maksimum yeşil, max-red, mandatory geçiş ve request/defer/override/reject protokolünü simülasyon yayınlamalı; AI tüketmeli, kuralları kopyalamamalı. **Simülasyon + paylaşılan**. | Evet: güvenli eylem kontrolü yok. |
| C2 Critical | S2:47–51 ve S4:28–35: JSON/time var; end flags, reason, final/continuation yok. AI yalnız truncation'da gerçek devam maskesiyle bootstrap yapar. | 3900 s horizon'un terminal/truncation anlamı, erken bitiş/hata ayrımı, dt/karar sınırı, final snapshot/mask ve kapatma sırası kesinleşmeli. **Paylaşılan; simülasyon veri sağlar, AI adapter taşır**. | Evet: doğru RL geçişi kurulamaz. |
| H1 High | S2:79–92; AI rewards.py:155–174,225–232: anlık waiting monoton sayaca uymaz; throughput state'te değil ve son-step sayacı. | State ve reward için waiting tanımı, interval/cumulative window/origin, mikro-adım throughput toplamı ve switching olayı kararı. **Simülasyon + AI**. | Evet: güvenilir reward/eğitim için. |
| H2 High | S5:87–98, S4:50–57 ve dosya envanteri: yalnız final 1/2/3 hazır; keyfi seed'li çekirdek fonksiyon var fakat training/validation dosya/API akışı hazır değil. | Ayrı training/validation üretim arayüzü, seed/provenance manifest'i ve AI context enforcement; reserved set korunmalı. **Simülasyon + AI**. | Evet: ayrık eğitim/validation yapılamaz. |
| H3 High | S2:24–45, S4:25–27 ve check_connection:14–16: start/getConnection/get_state hata yollarında cleanup garantisi yok; start dışarıdaki try/finally öncesinde. | Bağlantı etiketinin/sürecin tek sahibi, kısmi-start temizliği, asıl hatanın korunması ve tekrarlı reset/close testleri. **Simülasyon; AI adapter sınırında ortak sorumluluk**. | Evet: güvenilir tekrarlı episode/fault acceptance için. Statik risk; runtime sızıntı gözlenmedi. |
| H4 High | S8:56–61 ve S4:41–42: temporary_static var; FT/RB ve ortak FT warm-up yok. AI protokolünde üç kontrolcü karşılaştırması planlı. | Onaylı FT/RB ve ortak 300 s warm-up/handoff politikası yayınlanmalı; AI reward/sayaç başlangıcı buna bağlanmalı. **Simülasyon + paylaşılan**. | Evet: adil pilot/final karşılaştırma için; adapter tasarımını tek başına engellemez. |
| H5 High | S3:13–47, S4:30–45,67–71: farklı kohort/pencere; remaining/phase/safety/override alanları eksik; CSV overwrite ve provenance yok. | Kohort/uç noktalar, sansür/undeparted ve boş koşular, gerekli sayaçlar; run ID/şema/manifest ve çakışmayan çıktı sahipliği. **Simülasyon + backend + paylaşılan**. | Evet: bilimsel değerlendirme kabulü için. |
| M1 Medium | S1:10–25, S2:70–87 ↔ AI ai_p0.toml:5, synthetic_candidate, candidate_config.py:60–68: center/merkez, raw schema 1.0 ve gerçek şeritler sentetik adayla aynı değil. | Onaylı üretim ID/lane/sürüm/birim/normalizasyon konfigürasyonu ve field dönüşümü; 29 boyutu sabitleme yok. **AI + paylaşılan**. | Ayrı dış engel değil; AI-P5'in planlı config/adapter işi, canlı kullanım öncesi tamamlanmalı. |
| M2 Medium | S2:33–35, requirements ve S8:8–15,61: program PATH'ten; Python hedefi/test matrisi yok; simülasyon otomatik testleri yok. | Açık binary/version seçimi ve 3.12 ortamında provider contract/smoke test planı; dört SUMO pini korunmalı. **Simülasyon + backend/paylaşılan**. | Statik pin çatışması yok; runtime teslim kontrolü AI-P5 kabulünde gerekli. |

Kesin doğrulananlar: dosya/metot/alan eksikleri, veri eşleme farkları, mevcut
statik fazlar ve seed/config sınırlarıdır. Start hata sızıntısı, dt değişikliğinde
etki ve undeparted XML uç durumları **statik risk/karar** olarak ayrılmıştır;
bu incelemede hata enjeksiyonu veya runtime deneyi yapılmadı.

## Paylaşılan Python/dependency durumu

Simülasyon requirements'i `eclipse-sumo`, `sumo-data`, `traci`, `sumolib` için
ayrı ayrı **1.29.0** ister. Mevcut AI `.venv312` distribution metadata'sında
dördü de 1.29.0'dır; doğrudan pin çatışması veya eksik paket görülmedi. Kaynakta
simülasyona özel Python sürüm bildirimi yoktur. AI'nin 3.12.16/ARM64 ve 263 test
kanıtı bu Simulation sınıfının start/step/safety/CSV akışını doğrulamaz.
Önceki headless sürüm/import kontrolleri de gerçek entegrasyon testi yerine geçmez.
Bu görevde paket kurulmadı, interpreter/venv veya shared requirement değiştirilmedi.

## Meryem ve Halid'e somut sorular

**Meryem:**

1. Center/LANE_IDS ve 12 fazın bu sürümü ortak sözleşme olarak onaylı mı?
   Geçici 30/10/3/2 ile önerilen min/max ve 180 s max-red politikası ne zaman
   ayrı safety API'sinde yayınlanacak; müdahale önceliği ve gerekçe kodları neler?
2. Safety hangi karar anlarında hangi maskeyi verir? Sarı/all-red boyunca
   current/applied green target, elapsed green, deferred/override sonucu ve
   bir sonraki karar zamanı nasıl bildirilecek?
3. SUMO step-length ve RL karar aralığı nedir? 3900 s zaman sınırı ile boş ağ,
   hata veya erken bitiş nasıl ayrılır; final observation/continuation mask hangi
   anda alınır? Normal time horizon sessizce terminale çevrilmemeli.
4. Waiting state snapshot'ı ile reward interval/cumulative ölçüsü nasıl ayrılacak;
   throughput hangi kesitte/pencerede, switching hangi uygulama olayı üzerinden
   hesaplanacak? Window/origin/reset ve warm-up dışlama sözleşmesi nedir?
5. Train/validation ve pilot seed listeleri için onaylı üretim yolu/manifest'i
   ne olacak? FT/RB ve ortak FT warm-up sonrası kontrol devri ne zaman push edilecek?
6. Partial-start, tekrarlı reset/close, empty cohort ve unfinished/undeparted
   örnekleri için beklenen hata/kayıtlar ve provider testleri paylaşılabilir mi?

**Halid / ortak karar:**

1. Python 3.12.16 ve dört SUMO pininin ortak runtime/binary seçimi nasıl sabitlenecek?
2. Raw schema 1.0, işlenmiş AI state sürümü ve birim/window/feedback metadata'sı
   hangi ortak JSON/API sözleşmesiyle bağlanacak; onay/sürüm sahibi kim?
3. Run ID, ağ/rota/talep/seed/code hash'i, kontrolcü ayarları ve sonuç dosyaları
   hangi şemayla saklanacak? CSV overwrite yerine çıktı sahipliği nasıl sağlanacak?
4. Güncel AI-P4.1'i koruyan entegrasyon dalı ve handoff sırası nasıl olacak?
   Simülasyon dalındaki eski AI-P4 ağacını kopyalayarak düzeltmeler geri alınmamalı.

## Önerilen AI-P5 kapsamı ve hazır oluş

Önce C1/C2 protokolleri ve H1/H2 veri/seed sözleşmeleri yazılı onaylanmalı;
uzakta eksik safety/controller işleri yayınlanmalı. Ardından ayrıca yetkilendirilen
AI-P5, mevcut SimulationAdapter'a gerçek SUMO adapter/factory bağlamayı,
onaylı production config/şema/ödül ölçümlerini, warm-up ve karar penceresi
orkestrasyonunu, final/continuation ve cleanup köprülerini kapsayabilir.
Sınırlı provider/adapter sözleşme testleri ve deterministik seed/senaryo tekrarları
kabul adımı olmalıdır. Safety/FT/RB simülasyonda, backend/depolama Halid'de kalmalı;
AI katmanı doğrudan faz değiştiren veya safety kurallarını çoğaltan kod yazmamalı.

**Planlama için yeterli gerçek ağ/ölçüm temeli vardır; canlı AI kontrollü pilot
için hazır değildir.** 29 boyut, reward katsayıları, safety süreleri ve final
değerlendirme protokolü burada kesinleştirilmedi. AI-P4.2/AI-P5 başlatılmadı.

Son Git kontrolünde AI dalı/HEAD ve izlenen dosyalar değişmemiştir;
tek yeni, izlenmeyen dosya bu rapordur. Yeni AI test sonucu, simülasyon performans sonucu,
gerçek deney veya runtime uyumluluk başarısı iddia edilmez.
