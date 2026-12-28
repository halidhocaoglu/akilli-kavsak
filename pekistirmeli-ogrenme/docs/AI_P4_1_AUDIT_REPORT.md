# AI-P4.1 — Teknik denetim ve hedefli sağlamlaştırma

28.12.2026. Depo: `halidhocaoglu/akilli-kavsak`; kök
`/Users/oguzsakkaf/Desktop/akilli-kavsak`; dal `ozellik/yapay-zeka`.
Başlangıç ve son HEAD: `52a137874c6c9c3fca45296da7080068ddf1bf63`.
Başlangıç çalışma ağacı temizdi. Commit, stage, push, merge/rebase, PR veya
Git/kimlik doğrulama yapılandırması değişikliği yapılmadı.

## Kapsam ve sonuç

`rl_engine` altındaki config/candidate, adapter sözleşmesi ve mock, ortam/şema,
eylem/ödül, DQN/network/replay/optimizasyon, training/validation/checkpoint/çıktı
ve CLI birlikte incelendi. Dört TOML, bağımlılık bildirimleri, mevcut testler ve
Türkçe mimari/deney/entegrasyon/çıkarım/geliştirme belgeleri karşılaştırıldı.
Kontroller mevcut mock altyapısını kullandı; gerçek SUMO çalıştırılmadı.

**Doğrulanmış kök bulgu sayısı: P0=0, P1=3, P2=4, P3=1.** P1/P2 bulgularının
tamamı giderildi. Açık P0/P1 yoktur. P3 yalnızca mevcut biçim uyarısıdır.
Hipotetik riskler ve onaysız üretim sözleşmeleri bu sayıya eklenmedi.

## Bulgular, kanıt ve uygulanan çözüm

| ID / seviye | Kanıt, etki ve etkilenen bileşen | Çözüm / durum |
|---|---|---|
| F01 — P1 | `training/runner.py::_environment` yalnızca ödülün sentetik etiketini kontrol ediyordu. Aynı etiketle `SyntheticConstantReward(123)` veya farklı waiting ağırlığı kabul ediliyor; log/checkpoint ise bildirilen aday ödülü kaydediyordu. Böylece çalışma ve resume metadata'sı gerçek öğrenme ödülüyle çelişebiliyordu. İki factory testi eski kodda hata beklerken başarılı eğitim yaptı. | Trainer'ın mevcut araştırma adayı akışında `CandidateWeightedReward` ve tam `CandidateRewardConfig` eşitliği, hem eğitim hem validation ortamında zorunlu. Uyuşmazlık kaynak kapatılarak öğrenmeden önce reddedilir. Ortamın genel, değiştirilebilir RewardCalculator arayüzü korunmuştur. **Giderildi.** |
| F02 — P1 | `training/runner.py` auto-reset dış bilgisini kontrol ediyor, ayrıştırılan `final_info` içindeki `next_observation_source=reset`, evaluation context/seed=1 bilgisini yeniden kontrol etmiyordu. Training replay kaydı kabul edilebiliyor, validation yanlış final seed'iyle model seçimine katılabiliyordu. Geçerli final gözleme rağmen logdaki action_status, dış reset bilgisinden `None` oluyordu. | Eğitim ve validation ortak `_step_payload` denetimini kullanır: final gözlem/bilgi birlikte ayrılır; gerçek final kaynağı, senaryo, seed, context ve etiketler doğrulanır. Replay ve feedback günlüğü final bilgiye bağlanır. Reset gözlem final yerine kullanılmaz. **Giderildi.** |
| F03 — P1 | `dqn/agent.py` Adam mutasyon bloğu yalnızca Exception yakalıyordu. Gerçek optimizer adımı sonrası enjekte edilen KeyboardInterrupt ajanı fail-stop işaretlemiyordu. Target kopyasının ortasında hata da kısmen güncellenmiş hedefle devam izni bırakıyordu. Bu durum, ağ/Adam/sayaç veya hedef tutarsızlığıyla öğrenmeye devam ettirebilir. | Optimizer ve target kopyası mutasyonlarındaki BaseException ajanı kullanılamaz işaretler ve gradientleri temizler. KeyboardInterrupt/SystemExit anlamı korunur; normal target-copy hatası kontrollü DQNError olur. Yeniden kurma/restore gerekir; rollback iddiası yoktur. **Giderildi.** |
| F04 — P2 | `training/checkpoint.py::restore_agent`, `step=True` tensorunu `optimizer_steps=1` ile eşit sayıyordu. Bozuk checkpoint kabul edilip canlı trainer değiştikten sonra sonraki gerçek Adam adımı `Long can't be cast ... Bool` hatası veriyordu. | Adam step'i sıfır boyutlu, sonlu float32/float64 tensor ve kayıtlı sayaçla eşit olmalı. Bozuk veri yeni ajan üzerinde reddedilir; canlı ajan, global RNG ve çıktı yolu değişmez. **Giderildi.** |
| F05 — P2 | `environment/schema.py::validate_vector` Box sınırlarıyla yetiniyordu. One-hot alanındaki tüm sıfır, iki adet 1 veya `[0.5,0.5,0,0]` geçebiliyordu. Ham encode doğruydu; doğrudan vektör/replay/checkpoint girişinde kodlama semantiği eksikti. | Özellik sırasından türetilen her one-hot segmentte yalnızca 0/1 ve tam bir aktif kategori aranır. Yeniden sıralanmış şemada ve replay girişinde regresyon var; sabit 29 boyut/offset kullanılmaz. **Giderildi.** |
| F06 — P2 | `training/output.py::write_json` doğrudan `../outside.json` veya mutlak adla çağrıldığında geçici dizindeki ilgisiz dosyayı değiştiriyordu. Ayrıca `.git` içinde rev-parse --show-toplevel başarısızlığı, Git metadata altına deney çıktısı oluşturmayı mümkün kılıyordu. İlk yol mevcut CLI sabit dosya adlarında değil, hatalı yardımcı API çağrısında erişilebilirdi; ikinci yol çıktı konfigürasyonuyla erişilebilirdi. | JSON yazımı yalnızca tek `.json` dosya adı kabul eder; dizin kaçışı/mutlak ad reddedilir. Deney dizini oluşturulmadan Git metadata içinde olma kontrolü yapılır. Testler yalnızca geçici dosya/depo kullandı. **Giderildi.** |
| F07 — P2 | `training/runner.py` asıl adapter hatasını raporlarken log yazımı da başarısızsa yalnızca OSError yükseltiyordu. Geçersiz factory ortamını kapatma hatası da asıl TrainingError'ı maskeliyordu. İki hata-enjeksiyon testi bunu gösterdi. | Her iki hata, sıralı BaseExceptionGroup içinde korunur. Mevcut ortam cleanup davranışı değiştirilmedi. **Giderildi.** |
| F08 — P3 | Başlangıç commit'inde `training/output.py:55` ve `training/synthetic.py:32` sonunda boş satır vardır. `git show --format= --check HEAD -- ...` iki EOF uyarısı verir. Runtime veya deney doğruluğuna etkisi yoktur. | Kapsam dışı biçim temizliği yapılmadı; tarihsel uyarı **açık** bırakıldı. Yeni değişikliklerin `git diff --check` sonucu temizdir. |

Regresyon kanıtları: [yeni çapraz bileşen testleri](../tests/training/test_audit_regressions.py),
[DQN matematik ve mutasyon testleri](../tests/dqn/test_optimization.py),
[one-hot vektör/replay testleri](../tests/engineering/test_state.py).

## Bağımsız matematik ve korunan davranışlar

Standart DQN değiştirilmedi. Yeni elle hesaplı üç satırlı testte seçilen Q
değerleri `[1,-2,4]`; target çıkışı `[-4,50,-2]`, gamma=0.5 ve farklı geçerli
maskelerle aktif/terminal/truncated hedefler `[1,-1,-1]` olur. Huber delta=2
kayıpları `[0,0.5,8]`, ortalama **17/6**; bias gradient normu **sqrt(5)/3**.
Gerçek optimizer çıktıları bu sabit beklentilerle uyuştu. Target gradyanı yoktur.
Mevcut testte online argmax ile target argmax farklıdır; standart DQN ile Double
DQN ayrımı da korunmuştur. Terminal satır target forward çalıştırmaz; yalnızca
truncation doğru final veri ve devam maskesiyle bootstrap yapar.

Şema dtype/shape/şerit ve özellik sırası, sabit normalizasyon, maske/selected
indeks, applied hedef ve ödülün birim/cumulative/interval tanımları incelendi.
Bu alanlarda yukarıdaki F05 dışında yeni doğrulanmış matematik hatası bulunmadı.
Adapter istekleri safety sınırından geçer; AI tarafında doğrudan SUMO fazı
değiştiren çağrı yoktur. Gerçek güvenlik kurallarının uygulandığı iddia edilmez.

Replay kapasiteyle sınırlıdır; öğrenme tensorlarına computation graph saklanmaz.
Online/target parametre sahipliği ayrıdır. Tekrarlı batch kopyaları ve Box
üretimi vardır; maliyet profillenmediğinden spekülatif optimizasyon yapılmadı.
Global RNG izolasyonu nedeniyle aynı süreçte eşzamanlı trainer desteklenmez.

## Test kalitesi ve gerçek doğrulama sonuçları

İlk 17 yeni test seçiminde **15 failed, 2 passed** görüldü: iki geçen test yeni
bağımsız DQN hesabı ve resume'da evaluation seed reddidir. Sonra Git metadata
çıktı sınırı ve validation auto-reset yolu ayrı ayrı başarısız testlerle
doğrulandı. İlk düzeltme sonrası 262 test geçti; son validation düzeltmesi
sonrasında tamamı yeniden çalıştırıldı. Bu ara başarısızlıklar kusurların yeniden
üretimidir; aşağıdaki nihai çalıştırmada başarısız test kalmamıştır.

| Nihai kontrol | Gerçek sonuç |
|---|---|
| Tam pytest, `-W error` | **263 passed in 11.19s** |
| Dağılım | 244 mevcut + 19 yeni test |
| Başarısız / atlanan / warning | **0 / 0 / 0** |
| CPU kesintisiz/resume | Mevcut bit eşitliği testi geçti |
| Validation izolasyonu | Başarı/hata yollarında RNG, ağ modları ve training state testleri geçti |
| MPS testleri | Atlanmadan geçti; CPU→MPS eşleme dahil |
| pip check | `No broken requirements found` |
| pyproject/requirements sürüm denetimi | Kurulu sürümlerle uyumlu |
| Kurulu yerel AI paketi | Kaynak `.py` dosyalarıyla aynı |
| git diff --check | Başarılı |
| Yeni untracked dosyaların ayrı whitespace kontrolü | Başarılı |
| Değişen dosyalarda gizli bilgi/artifact taraması | Bulgu yok; ignore kuralları doğrulandı |

Önceki testlerden hiçbiri kaldırılmadı, zayıflatılmadı veya skip edilmedi. Yeni
testlerde fault injection yalnızca hatanın oluştuğu sınırda kullanılır; bozuk
checkpoint gerçek kısıtlı serializer ile kaydedilip yüklenir, gerçek Adam adımı
çalıştırılır, JSON overwrite testi gerçek geçici dosyayı korumayı denetler.

## Sınırlı sentetik entegrasyon

Son kodla kurulu paket `/private/tmp` çalışma dizininden kullanıldı. Çıktı kökü:
`/private/tmp/akilli-kavsak-ai-p41-final-vq80gp18/`.

| Aşama | Bölüm | Ortam adımı | Adam güncellemesi | Planlı validation |
|---|---|---|---|---|
| `Trainer.run(episode_budget=2)` | 2 | 4 | 3 | 1 |
| Yeni trainer + açık resume | 4 toplam | 8 toplam | 7 toplam | 2 toplam |

Ek `validate()` çağrısından önce/sonra tam ajan snapshot'ı, global RNG ve
training progress karşılaştırıldı: aynı kaldı. `.aktrain` ve `.akmodel` güvenli
yükleyicilerle açıldı; replay insertions=8 ve validation seed=200 doğrulandı.
Bu kareler aksiyona tepki veren trafik dinamiği değildir. Sonuç, trafik başarısı
veya bilimsel model kalitesi kanıtı sayılmaz.

Başlıca gerçek komutlar, depo kökünden:

```sh
git rev-parse --show-toplevel
git rev-parse HEAD
git status --short --branch --untracked-files=all
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir install --no-build-isolation --no-deps ./pekistirmeli-ogrenme
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests -q -W error
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
git diff --check
git show --format= --check HEAD -- pekistirmeli-ogrenme/rl_engine/training/output.py pekistirmeli-ogrenme/rl_engine/training/synthetic.py
```

Odaklı önce/sonra testler ayrıca `python -m pytest` ile ilgili test node'ları
seçilerek yürütüldü. Sentetik kontrol mutlak `.venv/bin/python - <<'PY'` komutuyla
`load_training_config`, `synthetic_factory`, `Trainer.run(episode_budget=2)`,
yeni çıktı köküyle resume, `validate`, `load_artifact` ve `load_inference`
çağrılarını kullandı. Geçici çıktılar Git'e alınmadı. Bilinen ARM64
PyTorch/Xbyak sandbox kısıtı nedeniyle Torch komutları önceki onaylı sandbox
dışı ortamda çalıştırıldı; bu denetimin nihai testlerinde Xbyak hatası yoktur.

Yeni dependency eklenmedi. Yalnızca yerel AI paketi kaynak değişikliklerinden
sonra `--no-deps` ile güncellendi. Python 3.11.18, Torch 2.16.0, Gymnasium 1.4.0,
NumPy 2.4.6, pytest 9.2.0, SUMO/TraCI/sumolib 1.29.0 korundu.

## Kalan riskler ve üretim entegrasyonu

- Checksum bütünlük denetimidir, kaynak kimliği doğrulamaz. `weights_only=True`
  korunur; genel pickle fallback yoktur. Arbitrary untrusted artifact için tam
  CPU/bellek güvenliği iddiası yapılmaz; yalnızca güvenilir yerel dosya kullanılır.
- Resume bölüm sınırındadır. Simulator/bağlantı/bölüm içi durum saklanmaz.
  Kod/provider davranışı ve gerçek ağ/rota sürümleri metadata'dan kendiliğinden
  ispatlanamaz; factory sözleşmesinin ve verinin sürümlenmesi üretimde gerekir.
- Mevcut ortam kendi truncation bitişinde maskeyi boşaltır. Üretimde doğru
  final duruma ait `continuation_action_mask` olmadan training açık hata verir;
  terminale dönüştürme veya maske uydurma yapılmaz.
- Meryem: gerçek şerit/sıra/birim/ölçüm tanımları, sayaç origin/resetleri,
  ısınma/advance süreleri, safety maskesi, minimum/maksimum yeşil ve faz geri
  bildirimi sözleşmeleri hâlâ onay bekler. Bu audit bunları kesinleştirmedi.
- Halid: ortak artifact deposu/erişimi, model ve senaryo sürümleme, metadata/API
  kabulü ve üretim runtime sözleşmesi hâlâ kararlaştırılmalıdır.
- CPU testindeki bit eşitlik başka yazılım/donanıma veya CPU/MPS arasına
  genellenmez. Gerçek SUMO deneyleri, uzun eğitim ve performans benchmark'ı yoktur.

## Dosyalar, Git ve sonraki faz

Yeni: bu rapor ve `tests/training/test_audit_regressions.py`.
Değişen: `rl_engine/dqn/agent.py`, `rl_engine/environment/schema.py`,
`rl_engine/training/{checkpoint,output,runner}.py`,
`tests/dqn/test_optimization.py`, `tests/engineering/test_state.py` ve
`docs/AI_DEVELOPMENT_PLAN.md`. Toplam **2 yeni, 8 değiştirilmiş AI dosyası**.
Config/dependency dosyaları ve diğer ekiplerin/paylaşılan dosyaları korunmuştur.
Değişiklikler unstaged; yerel/uzak commit geçmişi aynıdır.

Yerel audit kabul koşulları sağlandı; açık P0/P1 yoktur. AI-P4.2 için ayrıca
tanımlanacak kapsam değerlendirilebilir; bu faz ve AI-P5 başlatılmadı. Gerçek
SUMO entegrasyonu yukarıdaki harici sözleşmeler tamamlanmadan hazır sayılmaz.
