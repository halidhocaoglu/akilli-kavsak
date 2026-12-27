# AI-P0 mimarisi ve karar kayıtları

## Bilginin statüsü

**Depoda doğrulanan:** başlangıç commit'i `b6da20392382cdc7904c9ead9352177ecc68458f`,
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

P0 çalışma zamanı standart kütüphane ile yeterlidir. pytest test gereksinimidir.
NumPy/PyTorch P1'de sayısal işlem ve ağlar gerektiğinde; pandas/matplotlib gerçek
sonuç analizi gerektiğinde değerlendirilmeli. Gymnasium ancak gerçek ortam
kontratı şekillendiğinde gerekçelendirilmeli. TensorBoard için henüz gereksinim
yoktur. Böylece ortak bağımlılık kararı alınmadan gereksiz paket eklenmez.

27.12.2026 PyPI JSON sorgusu: torch 2.16.0, Requires-Python >=3.11;
`torch-2.16.0-cp311-cp311-macosx_14_0_arm64.whl` mevcut. Yerel Python 3.11.18 ve
macOS 26.6.2/arm64 bu wheel etiketine aday olarak uyuyor; kurulum veya çalıştırma
testi yapılmadığından çalışma uyumluluğu kesinleşmiş değildir. PyTorch sürümü
kilitlenmedi ve ortak Python sürümü değiştirilmedi.

Kaynaklar: [PyPI torch meta verisi](https://pypi.org/pypi/torch/json),
[PyTorch kurulum](https://pytorch.org/get-started/locally/),
[MPS belgeleri](https://docs.pytorch.org/docs/main/notes/mps.html).
Değişebilen uyumluluk bilgisi paket kurulacağı zaman yeniden doğrulanmalıdır.
