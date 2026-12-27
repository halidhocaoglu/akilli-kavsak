# AI-P2 teslimi ve sonraki faza giriş koşulları

AI-P0 temeli commit 802feb6, AI-P1 ortamı 9fa7956 ile korunmuştur. AI-P2 mevcut
ortam üzerinden durum/normalizasyon, eylem kodlama ve ağırlıklı ödül adayını
ekler. Üretim state/reward seçimi hâlâ onaysızdır. DQN, ağ, replay, eğitim,
backend veya gerçek TraCI adapteri uygulanmadı; AI-P3 başlatılmadı.

## AI-P1 doğrulama kaydı (tarihsel)

Yerel depo kökü `/Users/oguzsakkaf/Desktop/akilli-kavsak`, dal
`ozellik/yapay-zeka`. Başlangıç temizdi. Yeni simülasyon/uygulama modülü veya
AGENTS.md bulunmadı. Değişiklikler yalnızca `pekistirmeli-ogrenme/` altında.
Bu uygulama kaydı sırasında AI-P1 için commit yapılmamıştı; sonraki Git checkpoint
9fa7956'dır. Push denemesi daha sonra HTTP 403 ile engellendi.

Gymnasium kurulmadan önce pip dry-run, mevcut Python 3.11.18 ile paket
çözümlemesini doğruladı. Gymnasium 1.4.0 / NumPy 2.4.6 ve dolaylı bağımlılıkları
yalnızca mevcut `.venv` içine kuruldu; SUMO/TraCI/sumolib 1.29.0 korundu.
Güncel sürümler requirements-runtime.txt içinde; ortak dependency kilidi değil.

Başlıca çalıştırılan komutlar (depo kökünden):

```sh
git rev-parse --show-toplevel
git remote -v
git branch -a
git status --short --branch --untracked-files=all
git log -3 --format='%h %s'
rg --files --hidden -g '!.git/**' -g '!.venv/**'
.venv/bin/python --version
.venv/bin/python -m pip list --format=json
.venv/bin/python -m pip install --dry-run --no-cache-dir --disable-pip-version-check --retries 0 'gymnasium>=1.2,<2'
.venv/bin/python -m pip install --no-cache-dir --disable-pip-version-check 'gymnasium==1.4.0' 'numpy==2.4.6'
.venv/bin/python -m pip install --no-build-isolation --no-deps ./pekistirmeli-ogrenme
.venv/bin/python -m pip check
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests/environment
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests/unit pekistirmeli-ogrenme/tests/integration
git diff --check
```

İlk tam koşu: 83 başarılı, 1 başarısız. Gymnasium env_checker maskeyi kullanmadan
ikinci eylemi örneklediği için dar sentetik maske eylemi reddetti. Checker testi
tüm eylemleri kullanılabilir yapan açık sentetik karelerle düzeltildi; gerçek
eylem doğrulaması ve dar/boş maske testleri gevşetilmedi. Checker'ın hedefli
tekrar koşusu geçti. Son kaynak ve paket kurulumu ile sonuçlar:

| Kontrol | Sonuç |
|---|---|
| AI-P0 regresyonu: tests/unit + tests/integration | 40 geçti, 0.08 saniye |
| AI-P1: tests/environment | 49 geçti, 0.22 saniye |
| Toplam son test grupları | 89 geçti; başarısız/atlanan 0 |
| Gymnasium env_checker | Açıkça sınırsız eylem maskeli sentetik fixture ile geçti |
| pip check | No broken requirements found |

Yeni testler reset/step, gözlem shape/dtype/sonluluk/şema/birim, eylem/faz/maske,
tekrarlanabilir reset, seed rezervi ve bağlam ayrımı, terminal/truncation,
adapter hataları, kısmi başlatma sonrası kapatma, kapatma hatasında retry,
işlem+cleanup hata gruplaması, sentetik ödül ve bağımsız paket importunu kapsar.

Yeni dosyalar: `requirements-runtime.txt`; `rl_engine/environment/` altında
`__init__.py`, `schema.py`, `traffic.py`; `rl_engine/rewards.py`;
`tests/environment/` altında `conftest.py`, `test_environment.py`, `test_schema.py`.
Değiştirilenler: AI README, `pyproject.toml`, `rl_engine/errors.py`, mimari,
entegrasyon sözleşmesi ve bu geliştirme planı. AI-P0 konfigürasyonu, adapterleri,
40 regresyon testi ve tarihsel P0 raporu aynen korundu.

Tüm ortam testleri mock üzerindedir. Kurulu paket importu ayrı, kaynak yolundan
bağımsız Python sürecinde sınanır. SUMO dosyaları ve sınırlı senaryo test komutu
olmadığı için gerçek SUMO entegrasyon testi yapılmadı. PyTorch kurulmadı.

## Üretim entegrasyonu için devam eden bağımlılıklar

1. Meryem gerçek ağ/rota/config dosyalarını ve sınırlı headless kontrol komutunu
   paylaşmalı. Güvenlik katmanı ve ölçüm sistemi arayüzü kesinleşmeli.
2. Şerit kimlik/sırası, ölçüm tanım/birimleri, faz eşlemesi, karar/adım süreleri,
   maskeler, boş eylem kümesinde ilerleme, talep/uygulama geri bildirimi, reset,
   gerçek terminal ve kesilme nedenleri onaylanmalı.
3. Üretim gözlem şeması, normalizasyon ve ısınma/ölçüm/ödül birikimi belirlenmeli;
   AI-P2'deki araştırma adayı üretim reward kararı sayılmamalı.
4. Halid ile AI konumu, ortak Python/dependency yönetimi, şema sürümleme,
   çıkarım/metadata/sonuç biçimleri ve artifact saklama kararlaştırılmalı.
5. Eğitim/validasyon seed listeleri ayrı seçilmeli; final 1,2,3 rezervi korunmalı.

## AI-P2 doğrulama ve teslim kaydı

Başlangıç: ozellik/yapay-zeka, HEAD 9fa79567e628f1e9b8a6f4800b868d9d713bbef5,
temiz çalışma ağacı. Yeni ekip modülü veya AGENTS.md bulunmadı. GitHub HTTP 403
engelini çözmek için herhangi bir kimlik/ağ/push işlemi yapılmadı. Değişiklikler
yalnızca AI dizininde; bu fazda commit, push, merge veya PR yoktur.

| Kontrol | Gerçek sonuç |
|---|---|
| İlk AI-P0/P1 regresyon koşusu | 89 geçti |
| Son tam test koşusu | 128 geçti, 0.55 saniye |
| Son koşu dağılımı | 89 mevcut + 39 AI-P2 testi |
| Son başarısız/atlanan | 0 / 0 |
| Gymnasium checker | Mevcut regresyon grubunda geçti |
| pip check | No broken requirements found |

İlk P2 test grubu ile toplam 126 test geçti. Sonrasında iki ek sınır testi
eklenirken, taşmayı artık daha erken yakalayan doğrulamanın hata metni bir testin
beklentisiyle uyuşmadı: 127 geçti, 1 başarısız. Bileşen taşması açık bir overflow
hatasıyla raporlanacak şekilde düzeltildi; son 128 testin tamamı geçti. Test
atlama veya xfail kullanılmadı.

Yeni kapsam: sentetik 29 boyutlu ve alternatif boyutlu durumlar, özellik/şerit/
kategori sırası, sabit normalizasyon, sürüm/birim/dtype/sonluluk/gerekli ölçüm
doğrulaması, eşleme/maskeler, bekleyen/uygulanan/override eylemler, ağırlıklı
bileşenler, disabled ölçümler, cumulative fark/interval pencere ayrımı, sayaç
düşüşü, sayısal taşma, seed rezervi, ortam cleanup ve kurulu paket importu.

Yeni dosyalar: `configs/synthetic_candidate.toml`, `rl_engine/actions.py`,
`rl_engine/candidate_config.py`; `tests/engineering/` altında `conftest.py`,
`test_actions.py`, `test_state.py`, `test_rewards.py`,
`test_environment_integration.py` (8 yeni dosya).

Değiştirilenler: `rl_engine/adapters/contract.py`, `rl_engine/environment/`
altında `__init__.py`, `schema.py`, `traffic.py`; `rl_engine/rewards.py`;
AI README ve mimari, entegrasyon, inference, geliştirme belgeleri (10 dosya).
Bildirilmiş P0 konfigürasyonu, eski 89 test ve diğer ekiplerin dosyaları korundu.

Ek bağımlılık eklenmedi; Python 3.11.18, Gymnasium 1.4.0, NumPy 2.4.6, pytest
9.2.0 ve SUMO/TraCI/sumolib 1.29.0 korundu. Yeni modüllerin kaynak dışından
importunu doğrulamak için yalnızca yerel AI paketi --no-deps ile yenilendi.
Temel AI-P2 komutları:

```sh
git status --short --branch --untracked-files=all
git log -5 --format='%H %s'
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir list --format=json
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests/unit pekistirmeli-ogrenme/tests/integration pekistirmeli-ogrenme/tests/environment
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir install --no-build-isolation --no-deps ./pekistirmeli-ogrenme
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
git diff --check
```

Tüm yeni sayısal değerler test fixture'larıdır; SUMO entegrasyonu, bilimsel
doğrulama veya eğitim sonucu değildir. Şeritler, normalizasyon limitleri, ölçüm
tanımları/pencereleri, doğrulanmış hedef yeşil bildirimi ve güvenlik kuralları
Meryem'den; ortak dependency/metadata/sonuç entegrasyonu Halid'den bekleniyor.

AI-P3 için boyut/eylem sayısı/schema metadata/maske/ödül ayrıntıları erişilebilir;
konfigüre edilebilir DQN geliştirme temeli hazır. Gerçek üretim entegrasyonu ve
bilimsel eğitim koşulları henüz hazır değildir. AI-P2 sonrasında duruldu.
