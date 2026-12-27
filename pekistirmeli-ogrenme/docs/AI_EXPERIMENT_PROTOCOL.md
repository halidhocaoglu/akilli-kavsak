# AI-P0 deney protokolü

Bu bir deney planıdır; hiçbir karşılaştırmalı sonuç veya eğitim çıktısı yoktur.
Talep değerleri varsayımsal senaryo verisidir; gözlemlenmiş gerçek trafik değildir.

| Boyut | Ekip bildirimi / mevcut plan |
|---|---|
| Toplam süre | 3900 saniye |
| Isınma | 300 saniye |
| Ölçüm | 3600 saniye |
| Senaryo | low, medium, high |
| Kontrolcüler | fixed_time, rule_based, dqn |
| Final değerlendirme seed | 1,2,3 |
| Başlangıç matrisi | 3×3×3 = 27 planlanan koşu |

Altı senaryo × on seed × üç kontrolcü = 180 koşu olası ileriki genişlemedir;
mevcut gereklilik veya tamamlanmış sonuç değildir. Eğitim ve hiperparametre
validasyonu için tohum seçilmedi. Konfigürasyon listeleri boş bırakıldı.
Seçildiklerinde eğitim, validasyon ve final kümeleri birbirinden ayrık olmalı;
1,2,3 final kümesinden çıkarılamaz. Birim testlerindeki 101 sayısı yalnızca mock
fixture'ıdır, eğitim seed kararı değildir. Final sonuçlarla model ayarlanmaz.

Karşılaştırmada aynı senaryo sürümü, talep üretimi, seed, süre, ağ, ölçüm tanımı
ve güvenlik koşulları tüm kontrolcüler için eşlenmeli. DQN için yalnızca eğitim
ve validasyon verisiyle seçilmiş sabit checkpoint kullanılmalı. Bu süreç P0'da
uygulanmadı; deney kimliği ve depolama formatı Halid ile belirlenecek.

Çözülmesi gereken konular:

- Isınmada hangi kontrolcü çalışır, DQN kararı/ödül birikimi olur mu? Ölçüm
  sayaçlarının sıfırlanması ve başlangıç durumu bütün kontrolcülerde aynı mı?
- Bekleme anlık mı birikimli mi, araç bazında mı; teleport, araç kaybı ve süre
  sonunda ağda kalan araçlar nasıl raporlanır?
- Ölçüm aralıkları, agregasyon ve eksik veri kuralları nedir?
- Talep üretimi hangi RNG/seed kullanır; senaryo/ağ/rota sürümü ve checksum'u
  nasıl saklanır? Çalışma sonu seed eşitliği rota eşitliğini garanti ediyor mu?
- Baz kontrolcü ayarları, güvenlik kuralları ve karşılaştırma koşulları nasıl
  sabitlenir; sonuç şeması ve dışa aktarım biçimi ne olur?

Metrik isimleri, ödül katsayıları ve istatistiksel değerlendirme yöntemi bu
sorular çözüldükten sonra ayrı kararla belirlenecek. Mock çıktıları bilimsel
trafik performansı veya gerçek entegrasyon kanıtı olarak kullanılmayacak.

## AI-P4 sentetik altyapı kontrolü

Ayrı `training_synthetic.toml` yalnızca mock için training 100/101 ve validation
200 kullanır; AI-P0'ın boş üretim seed listelerini değiştirmez. Gerçek trafik
deney tasarımı hâlâ onaysızdır. Model seçimi yalnızca validation mean_reward
veya mean_length üzerinden, açık yönle yapılır. Validation kendi ortamlarıyla
çalışır; replay/optimizer/epsilon/RNG/eğitim sayaçları değişmez. Ayrılmış final
1/2/3 seed'leri training/validation konfigürasyonunda reddedilir. Checkpoint ve
JSONL'de sentetik etiket korunur. Baseline karşılaştırması, hiperparametre arama
ve bilimsel final değerlendirme bu kontrolde yapılmaz.
