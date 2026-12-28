# AI-P4.4 — CPU/MPS performans ve kaynak raporu

28.12.2026. **Mevcut küçük DQN adayı için bu ölçümde hem çıkarım hem eğitimde CPU önerilir.**
Bu hesaplama benchmark'ıdır; trafik optimizasyonu, eğitilmiş trafik modeli veya
bilimsel kontrolcü performansı sonucu değildir. Başka ticari/edge donanıma
performans çıkarımı yapılmaz.

## Checkpoint ve ortam

AI-P4.3'ün 12 yeni + 2 değiştirilmiş AI dosyası
`db33539858b192bb5984eb4b0c71d1aa28a18720` commit'iyle
`feat(ai): implement experiment analysis and statistical evaluation` mesajıyla
normal push edildi. Yerel ve gerçek uzak feature HEAD eşit, upstream 0/0 ve
çalışma ağacı temiz doğrulandı. Sadece bu checkpoint gönderildi; AI-P4.4 gönderilmedi.
Kalıcı Git kimliği/auth ayarı değiştirilmedi. Audit'te açık bırakılan eski
`training/output.py` EOF boş satırı korundu; checkpoint ve yeni diff whitespace
kontrolleri temizdir. Checkpoint için regresyon suite'i tekrar çalıştırılmadı.

| Özellik | Gerçek kayıt |
|---|---|
| Sistem | macOS 26.6.2, build 25G83; ARM64 |
| İşlemci / çekirdek | Apple M2; 8 physical / 8 logical; os.cpu_count=8 |
| Kurulu bellek | 17179869184 byte = 16 GiB; boş RAM ölçümü değildir |
| Runtime | Python 3.12.16, PyTorch 2.16.0, NumPy 2.4.6 |
| MPS | Kullanılabilir; gerçek MPS ölçümleri yapıldı |
| Torch thread / interop | 4 / 8; değiştirilmedi |
| Güç durumu | Batarya, %67, şarjdan ayrılmış |
| Load average başlangıç/son | 2.769 / 2.871 / 3.490; aynı son kayıt; CPU yüzdesi değildir |
| Timer | perf_counter_ns / mach_absolute_time; monotonic; yaklaşık 41.7 ns çözünürlük |

Ölçüm sırasında başka suite/benchmark başlatılmadı. Arka plan yükü, saat hızı,
termal durum ve güç modu kontrol edilmedi; profiling dependency veya sistem ayarı
kurulmadı/değiştirilmedi. Sandbox sysctl/PyTorch ARM64 erişimini sınırladığı için
ölçüm onaylı sandbox dışı süreçte yürütüldü.

## Kapsam, girdiler ve yöntem

`rl_engine.benchmark` mevcut QNetwork, DQNAgent, InferenceService ve restricted
artifact yükleyicisini kullanır. `configs/dqn_candidate.toml` **128×128 ReLU,
float32, Adam, batch=64, minimum replay=1000, capacity=100000** adayı değiştirilmedi.
`synthetic_candidate.toml` boyutu/normalizasyonu belirler: bu örnekte 29 giriş,
4 eylem; üretim şeması değildir ve kodda 29 sabitlenmez. Bir boyut/iki eylem
üreten ayrı test bunu doğrular.

İki cihaz aynı ağırlıklar ve 129 şema-geçerli sentetik gözlemle çalışır.
1000 replay geçişi sabit yerel seed=100 ile oluşturulur; rewards yalnızca fixture
verisidir. Cihaz başına yeni agent/optimizer/replay kurulur; başlangıç online ve
target ağırlıkları aynıdır. Replay RNG başlangıç ve 28 update sonu durumları iki
cihazda eşit doğrulandı; aynı örnek dizisinin eşdeğer prefix'i kullanıldı.

Loader için artifact, **iki sınırlı scripted mock episode / 4 adım / 0 optimizer
update** ile mevcut pipeline'dan geçici dizinde oluşturuldu. Gerçek trafik
eğitimi yoktur; artifact bir benchmark fixture'ıdır. Üretim checkpoint'i veya
önceki sonuç değiştirilmedi; geçici model/checkpoint dosyaları koşu sonunda silindi.

- Her inference/network/copy case'i: 10 warm-up, 5 repetition × 20 işlem = 100 örnek.
- Artifact load: 1 warm-up, 5×3 = 15 örnek; dosya cache'i sıcak, cold disk testi değil.
- Optimizer: 3 warm-up, 5×5 = 25 ölçüm; toplam 28 update. Target sync aralığı 1000'e
  ulaşılmadı; uzun koşu/target-sync amortismanı ölçülmedi.
- MPS her warm-up ve ölçümün öncesi/sonrasında synchronize edilir. Timer ön bariyerden
  sonra başlar, son bariyeri içerir; asenkron submission CPU ile kıyaslanmaz.
- Resident network ölçümü girdiyi cihazda önceden hazır tutar; mevcut finite validation
  ve Python/framework giderlerini içerir, saf GEMM/kernel hızı değildir.
- `host_copy_to_device`: aynı `tensor.to(device, copy=True)` ifadesi; CPU'da host→host
  kopya, MPS'te host→device kopya + bariyer. Transfer dahil servis süresinden ayrı sunulur;
  sayılar birbirinden çıkarılarak yeni performans metriği uydurulmaz.
- Masked action, network + mask + argmax + scalar dönüşüdür. Service predict ayrıca
  şema/dtype/bounds doğrulaması ve kopyalar/transfer/metadata sonucunu içerir; Q dönüşü kapalıdır.
  Production inference API'sine batch eklenmedi; batch yalnız mevcut QNetwork'tedir.
- Load ölçümü biçim/integrity/compatibility/tensor doğrulaması, ağ kurulumu ve cihaz
  eşlemesini içerir. İlk model/agent kurulumu ve warm-up steady-state örneklere katılmaz.

Ortalama/median, örnek standart sapması (n−1), Type 7 p95 ve repetition ortalamaları
hesaplandı. Throughput = 1000 / ortalama_ms; batch throughput = batch × bu değer.
Bunlar kısa sentetik koşunun descriptive ölçümleridir; bağımsız uzun benchmark
seansları veya güven aralığı/significance iddiası değildir.

Global bütçe 110 s (üst sınır 120 s); gerçek run wall süresi **3.971 s**, başarılı işlem timer'ları toplamı **1.546 s**, toplam **2280** ölçüm. Süre sınırına takılmadı. Run wall import/CLI başlangıcını içermez. Bütçe her işlem öncesi kontrol edilir; tek bir sürücü çağrısını ortasından kesen hard timeout değildir.

İlk service+model+resident-input kurulumu CPU **5.554 ms**, MPS **13.373 ms**;
yeni agent ve 1000 replay kaydının hazırlanması CPU **113.263 ms**, MPS
**116.399 ms** ölçüldü. Bunlar cold process/import veya ilk MPS aktivasyonu
süreleri değildir; önceki fixture kurulumu ve framework cache'leri mevcuttur.

## CPU — temel gecikmeler

| İşlem | Ortalama ms | Median ms | Std ms | p95 ms | İşlem/s |
|---|---:|---:|---:|---:|---:|
| Ağ / tek vektör | 0.030010 | 0.032209 | 0.003394 | 0.033299 | 33321.70 |
| Ağ + maskeli seçim | 0.033777 | 0.034834 | 0.003098 | 0.038416 | 29606.23 |
| InferenceService predict | 0.101236 | 0.100209 | 0.003510 | 0.106361 | 9877.92 |
| Trusted artifact load | 3.469055 | 3.486916 | 0.048730 | 3.539004 | 288.26 |
| Optimizer update, B=64 | 7.833465 | 7.819458 | 0.076851 | 7.953641 | 127.66 |

## MPS — temel gecikmeler

| İşlem | Ortalama ms | Median ms | Std ms | p95 ms | İşlem/s |
|---|---:|---:|---:|---:|---:|
| Ağ / tek vektör | 0.512693 | 0.501916 | 0.046419 | 0.577211 | 1950.48 |
| Ağ + maskeli seçim | 0.642443 | 0.646375 | 0.042650 | 0.704110 | 1556.56 |
| InferenceService predict | 1.238933 | 1.239834 | 0.052678 | 1.334648 | 807.15 |
| Trusted artifact load | 4.782644 | 4.765166 | 0.142413 | 5.036296 | 209.09 |
| Optimizer update, B=64 | 26.377543 | 26.623917 | 0.523884 | 26.992675 | 37.91 |

## Batch ağ ve kopya ölçümleri

Aşağıdaki throughput yalnız validated resident network gözlemi/s'dir; servis veya
trafik kontrol karar hızı değildir. Tüm batch case'lerinde 100 örnek vardır.

| Batch | CPU ort. ms | CPU p95 ms | CPU gözlem/s | MPS ort. ms | MPS p95 ms | MPS gözlem/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.029149 | 0.032250 | 34306 | 0.466908 | 0.488916 | 2142 |
| 16 | 0.039065 | 0.042002 | 409570 | 0.605890 | 0.705246 | 26407 |
| 64 | 0.043399 | 0.047676 | 1474698 | 0.600662 | 0.650208 | 106549 |
| 128 | 0.054512 | 0.056850 | 2348121 | 0.659738 | 0.836217 | 194016 |

| Kopya batch | CPU ortalama ms (host→host) | MPS ortalama ms (host→device) |
|---|---:|---:|
| 1 | 0.000536 | 0.149775 |
| 16 | 0.000603 | 0.153698 |
| 64 | 0.000635 | 0.156179 |
| 128 | 0.000707 | 0.151956 |

Optimizer güncellemesi throughput'u CPU **127.66 update/s** (8170 transition/s), MPS **37.91 update/s** (2426 transition/s). Replay örnekleme/şema doğrulaması, transfer, forward/backward, clipping, Adam ve finite kontrollerini içerir; saf backprop süresi değildir.

## Bellek ve sayısal tutarlılık

| Koşu sonu snapshot | CPU | MPS |
|---|---:|---:|
| Process RSS MiB | 308.8594 | 477.5469 |
| Process lifetime peak RSS MiB | 308.8594 | 477.5469 |
| MPS current allocated MiB | None — uygulanamaz | 0.5735 |
| MPS driver allocated MiB | None — uygulanamaz | 8.6250 |

RSS `ps` (KiB→byte), process peak `getrusage` (macOS byte) ile alınır. MPS
API'leri current allocation / driver allocation / recommended max verir.
Önerilen MPS bütçesi yaklaşık **11.84 GiB**; boş/kullanılabilir fiziksel RAM değildir.
MPS öncesi current allocation API'si gerçekten 0 bildirmiştir; CPU'ya uygulanamayan
MPS alanları None'dır. API kısıtında None + neden döndürülür, 0 uydurulmaz.

Bunlar işlem bazında GPU peak ölçümü değildir. CPU ardından MPS aynı süreçte
çalıştı; process peak kümülatiftir, driver cache ve framework kurulumunu da içerir.
Unified memory alanları RSS ile örtüşebilir; sayılar toplanmaz. Ayrı süreç,
soğuk cache, enerji/termal profil veya uzun süreli bellek plateau testi yapılmadı.

CPU ve MPS'nin 129 gözlemde Q çıktıları sonludur; `rtol=1e-4`, `atol=1e-5`
ile allclose geçti. En büyük mutlak fark **2.682209014892578e-7**. Maskeli eylem
uyumsuzluğu **0**; InferenceService Q ve seçilen eylemi de CPU referansına uydu.
Bit eşitliği talep edilmedi; tolerans ölçüm sonucuna göre değiştirilmedi.

## Öneri ve sınırlamalar

Bu konfigürasyonda servis çıkarımı CPU'da yaklaşık **12.24×**, optimizer update
CPU'da **3.37×** daha düşük ortalama gecikme verdi. **Mevcut eğitim ve tek-gözlem
çıkarımında CPU** seçilmelidir. MPS desteği işlevsel kalır; sessiz fallback yoktur.
Küçük ağ, mevcut finite kontrolleri, host scalar dönüşleri, transfer ve senkronizasyon
maliyetleri bu sonucu etkiler; hangi giderin ne kadar pay aldığı profile edilmedi.
Daha büyük ağ/batch veya farklı veri akışı için hız üstünlüğü çıkarımı yapılmaz.

Mevcut güç/yük koşullarındaki tek kısa seanstır; makineyi kilitleme, frekans/güç
ayarı veya gereksiz stres/uzun benchmark yapılmadı. Edge hedefi için aynı ağırlık,
şema/batch/validation yolu ve backend sürümü gerçek cihazda yeniden ölçülmeli;
startup/steady latency, kuyruk/transfer, RSS/accelerator memory, güç ve termal
kısıtlar kaydedilmelidir. MacBook sonucu test edilmemiş ticari donanımın kapasitesi
veya gerçek trafik karar deadline'ı için garanti değildir.

## Tekrar çalıştırma ve doğrulama

AI dizininden mevcut Python 3.12 interpreter ile:

```sh
../.venv312/bin/python -m rl_engine.benchmark --output-dir /private/tmp/yeni-benchmark-dizini
```

Çıktı dizini yeni olmalıdır; mevcut veri üzerine yazılmaz. Git source veya `.git`
içine çıktı reddedilir; ignored sonuç dizini veya Git dışı yer seçilir.
Warm-up/iteration/repetition/device/wall budget CLI'dan; batch, load/training
iteration'ları, replay limiti, tolerans ve seed typed BenchmarkConfig üzerinden
ayarlanabilir. Ayarlar rapora dahil edilir. Geçersiz ayar, operation hatası,
MPS yokluğu veya bütçe aşımı açık status/error üretir; eksik ölçüm None kalır.
Global Python/NumPy/Torch RNG durumu korunur.

**448 mevcut + 34 yeni = 482 test**: Python 3.12.16'da **482 geçti / 15.24 s**;
Python 3.11.18'de **482 geçti / 15.96 s**. Son çalıştırmalarda hata/skip/test
uyarısı **0/0/0**; CPU/MPS mevcut regresyonları da geçti. Odaklı 34 test ayar,
timer/sync, descriptive istatistik, seed/dinamik boyut, tolerans, None kaynaklar,
output isolation ve failure reporting'i minimal iş yüküyle doğrular; sabit
hardware performans eşiği yoktur. İki `pip --no-cache-dir check` temizdir;
bağımlılık veya ortam kurulumu/yükseltmesi yapılmadı. Yeni diff ve dosyalarda
whitespace kontrolü temizdir; eski audit EOF bulgusu bu kapsamda düzeltilmedi.

Yeni: `rl_engine/benchmark.py`, `tests/benchmark/{__init__,test_benchmark}.py` ve
bu rapor. AI README güncellendi. Shared/simülasyon/backend dosyası değişmedi.
AI-P4.4 dosyaları staged/committed/pushed değildir; AI-P5 veya akademik metodoloji
çalışması başlatılmadı.

## Ölçüm kaydı

- Ölçümün Git tabanı: `db33539858b192bb5984eb4b0c71d1aa28a18720`; dirty=True (benchmark kodu henüz commit edilmedi).
- Benchmark kaynak SHA-256: `257f926df546c63c961b1d8cfe6c9ed4e28f2b12c0bc341fa04d42111556e080`.
- Girdi SHA-256: `c62b17474d1b2ba8d08dd7e8e208ac18fc54c45a9af52db850f683577402e125`.
- Ortak başlangıç ağırlığı SHA-256: `7ad63148927f4dfa1973eaa07c976ef4e00d7d6112a6941d10c12a72540c1f50`.
- Yerel/Git dışı ham JSON: `/private/tmp/akilli-kavsak-ai-p44-benchmark-20261228-01/benchmark.json`; bütün case'lerde mean/median/std/p95, sayılar, repetition ortalamaları, kurulum/warm-up süreleri, kaynak ve hata alanları içerir.
