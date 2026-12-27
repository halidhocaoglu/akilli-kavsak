# AI-P1 teslimi ve sonraki faza giriş koşulları

AI-P0 temeli commit 802feb6 ile korunmuştur. AI-P1 yalnızca mevcut adapter
üzerinden Gymnasium ortamı, açık gözlem şeması, seed/bölüm yönetimi ve
değiştirilebilir ödül arayüzünü kapsar. Üretim reward AI-P2'ye bırakılmıştır.
DQN, ağ, replay, eğitim, backend veya gerçek TraCI adapteri uygulanmadı.

## Doğrulama kaydı

Yerel depo kökü `/Users/oguzsakkaf/Desktop/akilli-kavsak`, dal
`ozellik/yapay-zeka`. Başlangıç temizdi. Yeni simülasyon/uygulama modülü veya
AGENTS.md bulunmadı. Değişiklikler yalnızca `pekistirmeli-ogrenme/` altında.
AI-P1 için commit, push, merge veya PR yapılmadı.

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

## AI-P2 öncesi bağımlılıklar

1. Meryem gerçek ağ/rota/config dosyalarını ve sınırlı headless kontrol komutunu
   paylaşmalı. Güvenlik katmanı ve ölçüm sistemi arayüzü kesinleşmeli.
2. Şerit kimlik/sırası, ölçüm tanım/birimleri, faz eşlemesi, karar/adım süreleri,
   maskeler, boş eylem kümesinde ilerleme, talep/uygulama geri bildirimi, reset,
   gerçek terminal ve kesilme nedenleri onaylanmalı.
3. Üretim gözlem şeması, normalizasyon ve ısınma/ölçüm/ödül birikimi belirlenmeli;
   gerçek reward tasarımı AI-P2 kapsamında ayrıca yapılmalı.
4. Halid ile AI konumu, ortak Python/dependency yönetimi, şema sürümleme,
   çıkarım/metadata/sonuç biçimleri ve artifact saklama kararlaştırılmalı.
5. Eğitim/validasyon seed listeleri ayrı seçilmeli; final 1,2,3 rezervi korunmalı.

AI-P2 için mock üzerinde reward arayüzü hazırdır; üretim reward kararı için
ölçüm/gözlem tanımları ve ekip onayları eksiktir. AI-P2 başlatılmadı.
