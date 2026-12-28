# AI-P4.3 — Deney analizi ve istatistiksel değerlendirme

Bu teslim `rl_engine.analysis` altında bağımsız Python altyapısıdır. SUMO,
eğitim orkestrasyonu, PyTorch veya backend import etmez; yeni bağımlılık yoktur.
Gerçek trafik verisi, üretim modeli, bilimsel performans sonucu veya ortak
backend/CSV sözleşmesi oluşturulmadı.

## Kesintiden kurtarılan ilerleme

Başlangıçtaki AI-P4.2 checkpoint/push kesintiden önce tamamlanmıştı:
`0281ffe1106c3b9a03f1f8bd3db3d35ecd035ebb`,
`feat(ai): implement secure standalone DQN inference service`.
Devam sırasında yerel HEAD, upstream ve gerçek uzak feature HEAD'i aynı;
upstream 0/0 ve çalışma ağacı temiz doğrulandı. Commit/push tekrarlanmadı.
Kesintiden kalmış AI-P4.3 dosyası veya kısmi çıktı yoktu; mimari inceleme korunarak
eksik uygulama, test ve dokümantasyon tamamlandı. AI-P4.3 commit/push edilmedi.

## İç şema ve matris

| Tip / işlem | Sözleşme |
|---|---|
| `MetricSpec`, `ResultSchema` | `ai-run-results-v1`; açık metrik adı, birim, tanım, iyileşme yönü, continuous/count, sınırlar ve run-percentile etiketi |
| `MeasurementWindow` | Episode başlangıcına göre warm-up ve pozitif ölçüm süresi; saniye |
| `RunResult` | Experiment/run ID, typed kontrolcü, senaryo, seed, context, pencere, status, metrikler, model ID, konfigürasyon/provenance, sentetik etiket ve neden |
| `ExperimentPlan` | Şema, keyfî senaryo/kontrolcü/seed tuple'ları, mevcut ExperimentProtocol, süreler ve beklenen ortak/senaryo/kontrolcü ayarları |
| `generate_matrix(plan)` | Sıralı `(scenario, seed, controller)` anahtarlarının Kartezyen çarpımı |
| `check_completeness(plan, runs)` | Eksik/yinelenen/başarısız/beklenmeyen/uyumsuz koşular ve uygun tamamlanmış koşu ID'leri |
| `analyze(plan, runs, configuration, comparisons)` | Bütünlük raporu, gruplu istatistikler ve senaryo içi eşli karşılaştırmalar |

Kontrolcüler `dqn`, `fixed_time`, `rule_based`; herhangi bir alt küme seçilebilir.
9 senaryo adı × 3 seed × 3 kontrolcü **81 planlı koşu** üretir; sayı/isimler kodda
sabitlenmez. Bu, dokuz gerçek rota/senaryo dosyası teslim edildiği anlamına gelmez.
Yeni senaryo dosyası veya deney sonucu üretilmedi.

Mevcut `ExperimentProtocol` ve `validate_context_seed` tekrar kullanılır.
Training/validation/final kümeleri ayrıdır; 1/2/3 rezervi korunur. Keyfî ek
evaluation seed'leri önce ayrılmış kümeye eklenmelidir; training/validation
seed'leri kendi açık listelerinde bulunmalıdır. Analiz final seed'lerini eğitim
ve model seçimi amacıyla yeniden kullanmaz.

`candidate_metrics()` on geçici tanım sunar: ortalama/maksimum/p95 waiting,
ortalama/maksimum queue, throughput, phase changes, safety violations, overrides,
remaining vehicles. Kullanıcı açık `MetricSpec` ile ad/birim/tanım/yön/sınırları
değiştirebilir. Metriklerin eksikliği `None`/JSON null/CSV boş hücredir; **0 gerçek
ölçümdür**. Sayılar sonlu olmalı; bool/sayısal string veri kabul edilmez. Count
metrikleri integer; varsayılan trafik metrikleri negatif olamaz.

Completed koşuda failure reason olamaz; failed/incomplete/excluded durumunda
neden zorunludur. Completed DQN koşusu model ID ister. DQN dışındaki kontrolcüde
model ID reddedilir. Metadata JSON değerlerinden immutable snapshot olarak
saklanır; bilinmeyen bilgiler uydurulmaz.

## Bütünlük ve eşlenebilirlik

Eksik koşu, aynı anahtar veya run ID için tekrar, beklenmeyen scenario/seed/
controller, yanlış context/experiment/sentetik etiket, pencere veya ayar farkı
açık issue üretir. Yinelenen grupta ilk/son koşu seçilmez; tüm kopyalar uygun
ölçüm kümesinin dışında kalır ve veri dosyalarında korunur.

Failed/incomplete/excluded koşular başarı sayılmaz. Eksik kontrolcü karşılığı
ayrıca raporlanır. Completed fakat eksik metrikli koşu diğer mevcut metrikler
için kullanılabilir; her metrikte eksik sayısı ayrı tutulur. `complete` yalnız
hiç issue yoksa True'dur; completed koşu sayısı metrik tamlığıyla aynı değildir.

Ortak `comparison_config`, senaryo bazlı `scenario_config` ve kontrolcü bazlı
`controller_config` planla eşit olmalıdır. Kontrolcülerin kendi ayarlarının
birbirine eşit olması istenmez; her biri kendi plan kaydıyla karşılaştırılır.
Onaylı DQN model ID varsa buna bağlanılır; verilmemişse farklı DQN modellerinin
tek kontrolcü grubunda karışması yine reddedilir.

Bu denetim bildirilen metadata'nın tutarlılığını kontrol eder; fiziksel deneyin
gerçekte aynı koşullarda yapıldığını kanıtlamaz. Network/rota/talep sürümleri,
ölçüm başlangıcı/kohortu, warm-up kontrolcüsü, güvenlik ve ölçüm tanımının ortak
konfigürasyona doğru kaydedilmesi kaynak sağlayıcısının sorumluluğudur. Henüz
onaylanmamış alanlara sessiz varsayılan verilmez.

## İstatistiksel tanımlar

Varsayılan grup `(controller, scenario)`; seed üzerinden bağımsız koşular
özetlenir. `group_by` ile controller/scenario/seed bileşimleri seçilebilir.
Boş gruplar bile planlanan matristen oluşturulur. Expected, eligible,
unavailable koşu sayıları; metrik bazında sample/missing/total sayıları ayrıdır.

`describe`: mean, median, **örnek standart sapması (n−1)**, min/max ve seçilebilir
kantiller. Kantiller Type 7 doğrusal enterpolasyonudur: `h=(n−1)p`; sıralı iki
komşu arasında enterpolasyon yapılır. Boş örnekte istatistikler None; tek örnekte
standart sapma None'dır. Kullanılamayan istatistik 0 olarak doldurulmaz.

Analiz birimi **run-level metrik**tir. Örneğin üç koşunun p95 ortalaması veya
kantili, araçların birleştirilmiş p95'i değildir; run-percentile alanları bu
uyarıyı taşır. Araçlar veya simülasyon adımları bağımsız tekrar sayılmaz.

Heterojen senaryolar varsayılan olarak havuzlanamaz. `scenario` gruptan
çıkarılacaksa açık `scenario_pooling="equal_run"` gerekir; her uygun koşu eşit
ağırlık alır. Eksiklikler senaryo ağırlıklarını dengesizleştirebilir; çıktıda
uyarılır. Bu seçenek eşit-senaryo ağırlığı veya yeni bilimsel protokol değildir.

## Eşli karşılaştırma ve güven aralığı

`ComparisonSpec(candidate, baseline, metric)` herhangi iki planlı kontrolcüyü
karşılaştırır. Her senaryo ayrı sonuç üretir; yalnız **aynı senaryo + seed**,
uygun koşul/pencere/ayar ve mevcut metrikle eşleşir. Eksik/uyumsuz çiftler neden
listesiyle kaydedilir; başka senaryodan/seed'den doldurulmaz.

- `absolute_difference`: metrik birimindeki **işaretli candidate − baseline**;
  mutlak büyüklük veya yüzde değildir.
- Lower-is-better: `(baseline − candidate) / abs(baseline) × 100`.
- Higher-is-better: `(candidate − baseline) / abs(baseline) × 100`.
- Özet yüzde, çift yüzdelerinin ortalamasıdır; ortalamaların oranı değildir.
- Baseline 0 ise yüzde tanımsızdır (0/0 dahil); çift mutlak fark analizinde
  kalır. Yüzde istatistiği/CI yalnız sıfır olmayan baseline alt kümesini kullanır;
  örnek sayısı ve zero-denominator seed'leri ayrıca raporlanır.

CI yöntemi **paired percentile bootstrap of mean**: eşli koşu farkları seed
çifti birimiyle yerine koyarak n adet örneklenir, her örneğin ortalaması alınır;
bootstrap ortalamalarının iki kuyruk kantili Type 7 ile hesaplanır. Varsayılan
2000 resample ve %95 güven düzeyi yapılandırılabilir; resample sınırı 100–100000.
İkiden az uygun çiftte CI None'dır. Yüzde CI'si yukarıdaki koşullu alt kümeye aittir.

Açık `analysis_seed` ve her comparison/scenario için ayrı yerel `random.Random`
akışı kullanılır; training/evaluation/global RNG değiştirilmez. Aynı veri/ayar/
runtime tekrarlanabilir sonuç ve byte düzeyinde aynı çıktı üretir. Kaynak sıra
değişimi ve yinelenen kayıtların sırası da sonucu değiştirmez. Runtime sürümü
çıktıda kayıtlıdır; farklı runtime'larda bit eşitliği garanti edilmez.

**Üç seed çok küçük örnektir.** Varsayılan uyarı eşiği 10'dur; üç seed uyarısı
kapatılamaz (eşik en az 4). Az veriyle bootstrap CI'nin kapsaması/dağılım
varsayımları güvenilir doğrulama sayılmaz; degenerate CI bile üstünlük kanıtı
değildir. P-değeri, anlamlılık, çoklu karşılaştırma düzeltmesi veya nedensellik
iddiası üretilmez. Sonuçlar keşif amaçlıdır.

## JSON/CSV ve çıktı sahipliği

JSON dataset sürümü `ai-experiment-dataset-v1`: plan/şema/seed politikası ve
doğrulanmış run kayıtları; desteklenmeyen sürüm, duplicate JSON key veya NaN/Inf
reddedilir. `load_results_json` typed plan ve kayıtları döndürür.

`CSVMapping` iç alan→kaynak kolon, metric→kolon, açık metadata sabitleri,
controller alias'ları ve eksik hücre token'larını tanımlar. Eksik run ID,
deney/pencere veya provenance otomatik uydurulmaz. Eksik metrik None kalır;
Meryem'in draft CSV'si, eksik deney bağlamı zenginleştirilmeden onaylı veri
sayılmaz. `vehicle_count` otomatik throughput'a çevrilmez. Duplicate header,
satır genişliği farkı, olmayan kolon ve hatalı numeric/bool değer reddedilir.
`internal_csv_mapping(schema)` kendi dışa aktarımımızın eşlemesidir.

`export_analysis(report, new_directory)` altı dosya üretir:

| Dosya | İçerik |
|---|---|
| `results.json`, `results.csv` | Normalleştirilmiş tüm koşular; başarısızlık/istisna nedenleri dahil |
| `analysis.json` | Plan, ayarlar/provenance, Python/analiz sürümü, tüm istatistikler ve çift detayları |
| `statistics.csv` | Uzun tablo: grup, metrik/birim, sayılar, istatistikler, quantile/warning JSON alanları |
| `comparisons.csv` | Senaryo/kontrolcü/metric, fark/yüzde, CI ve pair/missing/zero ayrıntıları |
| `completeness.json` | Tüm integrity issue'lar ve tamlık durumu |

Ham girdiler değiştirilmez. Çıktı dizini yeni/özel olmalı; mevcut dizin veya
dosya üzerine yazılmaz. Git içinde yalnız ignored çıktı konumu kabul edilir;
source ve `.git` reddedilir. Mevcut eğitim writer'ının dizin politikası ortak
`output_paths` yardımcısına taşınıp tekrar kullanılmıştır. Yayınlama atomik ve
no-overwrite'dır; geçici dosyalar temizlenir. `analysis.json` en son yayınlanır;
kesilen bir çıktı dizininde bu completion dosyası bulunmaz. Tekrar denemede yeni
dizin kullanılmalıdır. Çıktılar kalıcı demo/veri seti olarak depoya eklenmez.

## Doğrulama ve dosyalar

28.12.2026 tarihli son uygulama: **344 mevcut + 104 yeni = 448 test**.

| Ortam | Son tam suite | Hata / skip / test uyarısı | Süre |
|---|---|---|---|
| Python 3.11.18 ARM64 | **448 geçti** | 0 / 0 / 0 | 15.10 s |
| Python 3.12.16 ARM64 | **448 geçti** | 0 / 0 / 0 | 12.93 s |

Her ortamda açık interpreter ile çalıştırılan argümanlar:

```text
-m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests --capture=tee-sys -W error
```

Bu testler mevcut CPU/MPS kontrollerini de içerir; MPS testleri atlanmadı.
Yeni testler şema/seed koruması, 81 koşuluk matris, bütünlük, el hesabıyla
standart sapma/kantiller, eksik/0 ayrımı, yön/yüzde/zero denominator,
bootstrap tekrarlanabilirliği, küçük örnek uyarıları, global Python/NumPy RNG
koruması, senaryo ayrımı ve JSON/CSV/output izolasyonunu kapsar. Tek sınırlı
81 koşuluk sentetik integration fixture'ı geçici dizinde import→analysis→export→
reimport eşitliğini doğrular; hiçbir trafik performansı sonucu üretilmez.

İlk Python 3.12 tam çalıştırmasında **444 geçti, 4 mevcut installed-package import
testi hata verdi**. `akilli-kavsak-rl==0.1.0` metadata'sı editable görünmesine
rağmen isolated `-I` importunda `rl_engine` bulunmuyordu. README'de kayıtlı aynı
editable-hook sınırlaması doğrulandı. Yalnız yerel projenin aynı 0.1.0 sürümü,
geçici source/build kopyasından `--no-deps --no-build-isolation --force-reinstall`
ile normal kuruldu. Dependency kurulmadı/yükseltilmedi; ortam yeniden yaratılmadı.
Ardından isolated installed analysis importu ve **tam 448 test** geçti.
Testler zayıflatılmadı veya atlanmadı. Python 3.11 başarılı sonucu, bu onarımın
yalnız `.venv312` paket kurulumunu etkilemesi ve kaynak kodun değişmemesi nedeniyle
korundu; gereksiz tekrar yapılmadı.

İki `pip --no-cache-dir check` başarılı ve uyarısızdır. Torch 2.16.0,
NumPy 2.4.6, Gymnasium 1.4.0, eclipse-sumo/TraCI/sumolib 1.29.0, pytest 9.2.0
korundu. Önceden doğrulanan PyTorch/Xbyak ARM64 sandbox kısıtlaması nedeniyle
tam suite onaylı sandbox dışı yürütmeyle çalıştı. Git tracked ve yeni dosyaların
whitespace kontrolleri temizdir; AI-P4.3 staged dosyası yoktur.

Yeni: `rl_engine/analysis/{__init__,contracts,integrity,statistics,io}.py`,
`rl_engine/output_paths.py`, `tests/analysis/{__init__,conftest,test_contracts_integrity,test_statistics,test_io}.py`
ve bu belge. Değişen: AI `README.md` ve `rl_engine/training/output.py`.
Shared/simülasyon dosyası, dependency bildirimi veya Git kimliği değiştirilmedi.

## Açık entegrasyon kararları

Meryem ile gerçek metrik tanımı/kohortu/ölçüm penceresi, safety/override/remaining
sayaçları, FT/RB ve seed manifest'i; Halid ile ortak CSV/JSON sürümü, provenance,
deney/model kimliği, depolama ve transport kesinleşmelidir. Mevcut eğitim logları
reward/episode length verir; bunlardan trafik waiting/queue/throughput türetilmez.
Inference model metadata'sı provenance kaynağı olabilir; burada trafik başarısı
etiketi veya gerçek deney kaydı oluşturulmaz. AI-P5 ve sonraki aşamalar başlamadı.
