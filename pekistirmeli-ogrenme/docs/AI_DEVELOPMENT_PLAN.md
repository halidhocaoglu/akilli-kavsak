# AI-P3 teslimi ve sonraki faza giriş koşulları

AI-P0 temeli 802feb6, AI-P1 ortamı 9fa7956 ve AI-P2 durum/eylem/ödül temeli
2f547bf commit'leriyle korunmuştur. AI-P3 bağımsız standart DQN, Q-network,
uniform replay ve tek minibatch optimizer adımını ekler. Tam eğitim, production
SUMO entegrasyonu veya backend uygulanmadı; AI-P4 başlatılmadı. Üretim
state/reward/ölçüm ve güvenlik sözleşmeleri hâlâ onaysızdır.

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

## AI-P3 doğrulama ve teslim kaydı

Başlangıç: temiz ozellik/yapay-zeka, HEAD
2f547bfcb1637b297642ce9b074bc72745a1a36d. Yerel depoda yeni simülasyon/uygulama
modülü veya AGENTS.md bulunmadı. Yalnızca AI dizini değiştirildi; Git kimliği,
credentials ve global Python değiştirilmedi. Commit/push/merge/PR yapılmadı.
GitHub HTTP 403 için hiçbir çözüm veya push denemesi yoktur.

PyTorch önce `--dry-run --only-binary=:all:` ile çözümlendi. Ardından yalnızca
mevcut .venv içine macOS ARM64 cp311 wheel'i kuruldu. Python 3.11.18, NumPy
2.4.6, Gymnasium 1.4.0, pytest 9.2.0 ve SUMO/TraCI/sumolib 1.29.0 korundu;
hiçbir mevcut paket düşürülmedi. AI pyproject ve requirements-runtime güncellendi.

| Yeni bağımlılık | Kurulu sürüm |
|---|---|
| torch | 2.16.0 |
| filelock | 4.7.0 |
| fsspec | 2026.9.0 |
| networkx | 3.6.1 |
| sympy / mpmath | 1.14.0 / 1.3.0 |
| Jinja2 / MarkupSafe | 3.1.6 / 3.0.4 |

CUDA build=None ve CUDA bağımlılığı yok. CPU NumPy→Tensor→NumPy, forward ve
backward başarılı. MPS built=True, available=True; MPS forward/backward ve
agent predict/optimizer adımı başarılı. CPU testlerin güvenilir varsayılanıdır;
cihazlar arası bit düzeyinde eşitlik iddiası yoktur.

İlk sandbox CPU kontrolü ve pytest toplama PyTorch importunda
`Xbyak_aarch64::Error: internal error` ile abort etti; pytest çıkışı 134'tü ve
testler toplanamadı. Aynı sürüm sandbox dışında geçti. Paket downgrade veya
sistem ayar değişikliği yapılmadı. İlk sandbox dışı tam koşu 178 geçti ve yalnızca
geçersiz 1e100 ödülün float32 sınırıyla NumPy karşılaştırmasında bir overflow
uyarısı verdi. Sınır native float'a çevrilerek uyarı kaynağı düzeltildi ve MPS
ajan testi eklendi; son koşu -W error ile aşağıdaki sonucu verdi.

| Son kontrol | Gerçek sonuç |
|---|---|
| Tam pytest koşusu | 179 geçti, 5.84 saniye |
| Dağılım | 128 mevcut regresyon + 51 AI-P3 testi |
| Başarısız / atlanan / warning | 0 / 0 / 0 |
| CPU forward/backward ve NumPy köprüsü | Geçti |
| MPS network forward/backward | Geçti |
| MPS agent predict/optimizer | Geçti |
| pip check | No broken requirements found |

Sentetik optimizer matematiği: seçilen Q=[1,10], standart DQN hedefleri=[5,2],
gamma=0.5, delta=1. Mean Huber loss=5.5, selected_q_mean=5.5, target_mean=3.5,
gradient_norm=0.707107, clipped_norm=0.1; 1 optimizer adımında online parametreler
değişti ve target değişmedi. Bu yalnızca matematiksel birim/sentetik optimizasyon
testidir, trafik öğrenimi veya bilimsel performans sonucu değildir.

Yeni kapsam: dinamik ağ boyutları; CPU/MPS; online/target bağımsızlığı ve sync;
replay kapasite/eviction/sampling/kopya güvenliği; epsilon ve maskeler; salt okunur
predict; elle Bellman/Huber hesabı; selected-action gather; terminal/truncated
ayrımı, final veri kaynağı ve boş maskeler; gradient izolasyonu/clipping;
non-finite target/loss/gradient/parametre/Adam state; seed ayrımı; iki kare
ilerletilen mevcut mock ortamda tek güncelleme ve bağımsız paket importu.

Yeni dosyalar (13): `configs/dqn_candidate.toml`; `rl_engine/dqn/` altında
`__init__.py`, `config.py`, `network.py`, `replay.py`, `optimization.py`, `agent.py`;
`tests/dqn/` altında `conftest.py`, `test_config_network.py`, `test_replay.py`,
`test_agent.py`, `test_optimization.py`, `test_integration.py`.
Değiştirilenler (10): AI README, pyproject, requirements-runtime,
`rl_engine/config.py`, `rl_engine/environment/traffic.py`, `rl_engine/errors.py`
ve mimari/entegrasyon/inference/geliştirme belgeleri. Önceki 128 test korundu.
Paylaşılan dosyalar veya diğer ekiplerin modülleri değiştirilmedi.

Çalıştırılan başlıca AI-P3 komutları (depo kökünden):

```sh
git rev-parse --show-toplevel
git branch -a
git status --short --branch --untracked-files=all
git log -5 --format='%H %s'
sw_vers
uname -m
.venv/bin/python --version
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir list --format=json
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir install --dry-run --only-binary=:all: 'torch==2.16.0'
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir install --only-binary=:all: 'torch==2.16.0'
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir install --no-build-isolation --no-deps ./pekistirmeli-ogrenme
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
# Codex içinde pytest/PyTorch kontrolleri sandbox dışında onaylı yürütüldü.
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests --capture=tee-sys
.venv/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests --capture=tee-sys -W error
git diff --check
```

Ek salt hesaplama script'i gerçek torch sürümü/CUDA build'i, NumPy dönüşümleri,
CPU gradyanları ve MPS Linear forward/backward ile paket sürümlerini doğruladı.
Uzun eğitim, pahalı simülasyon, model artifact'ı veya gerçek SUMO testi yoktur.

## AI-P4 hazırlığı

Standart ajan temeli hazırdır. AI-P4 bölüm/eğitim orchestration'ı, senaryo-seed
seçimini, warm-up davranışını, validation planını, deney loglarını, checkpoint
save/restore/uyumluluk yaşam döngüsünü ve final-observation taşımasını kurmalıdır.
Mevcut ortam done durumunda maskeyi boşaltıp adapteri kapatır; yalnızca truncated
olan geçiş için doğrulanmış devam maskesi yoksa replay kaydı reddedilir. Bu
bilginin güvenlik katmanından kapatmadan önce nasıl alınacağı kararlaştırılmalı;
terminalmiş gibi davranmak veya maske uydurmak çözüm değildir. Üretim ölçüm,
gözlem, reward ve safety sözleşmeleri Meryem; ortak dependency/artifact/metadata
entegrasyonu Halid ile kesinleşmelidir. AI-P4 başlatılmadı.
