# AI-P0 sınırı ve sonraki faza giriş koşulları

AI-P0 teslimi: depo/ortam incelemesi; AI'ye ait bağımsız paket; doğrulanan
konfigürasyon; geçici simülasyon sözleşmesi; sentetik mock; gerçek otomatik
testler; deney, çıkarım ve metadata önerileri; ekip soru listeleri.

Bu fazda DQN, Gymnasium ortamı, network, replay, hedef ağ, ödül hesabı, eğitim,
hiperparametre araması, model tahmini, karşılaştırmalı değerlendirme veya sahte
checkpoint uygulanmadı. Bir sonraki faz otomatik başlatılmayacak.

AI-P1 öncesi giriş koşulları:

1. Meryem gerçek simülasyon dosyalarını ve sınırlı headless test komutunu
   paylaşmalı; güvenlik katmanı ile ölçüm sistemi arayüzleri kesinleşmeli.
2. Şerit kimlik/sırası, ölçüm birim/tanımları, faz eşlemesi, zamanlama, maske,
   talep/uygulama geri bildirimi, reset ve sonlanma davranışı onaylanmalı.
3. Halid ile AI konumu, ortak Python/dependency yönetimi, gözlem sürümleme,
   çıkarım/metadata/sonuç şemaları ve artifact saklama kararlaştırılmalı.
4. Gözlem tasarımı ve normalizasyon, ödül tasarımı, eğitim/validasyon tohumları,
   ısınma ve karşılaştırma protokolü onaylanmalı. Final seed rezervi korunmalı.
5. PyTorch/NumPy sürümü seçilip yalnızca uygun proje ortamına kurulmalı;
   CPU işlemi çalıştırılmalı. MPS isteğe bağlı ayrı kontrol olmalı.

Teknik borç: mevcut Protocol üretim adapteriyle sınanmadı; gerçek şema ve
zamanlama belirsiz. Test bağımlılıkları AI kapsamında sürümlendi, ortak/çok
platformlu kilit dosyası yok. Python >=3.11 AI tooling kararı ortak ekip
kararı değildir. Model artifact'ı ve pahalı çalışma üretilmedi.
