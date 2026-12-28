# Python 3.11 / 3.12 — Nihai AI uyumluluk doğrulaması

28.12.2026. **Python 3.12.16 / Apple Silicon ARM64 üzerinde AI-P4.1 uyumluluğu
istenen kontrollerle doğrulandı.** Bu rapor önceki, kurulum bekleyen ön incelemenin
yerine geçer. Gerçek SUMO trafik entegrasyonu veya bilimsel performans sonucu değildir.

## Depo ve değişiklik kapsamı

Depo `halidhocaoglu/akilli-kavsak`, dal `ozellik/yapay-zeka`, HEAD
`8337fa5f6da2b7b65284c7d213206da2252d68b8`. AI-P4.1 commit/push önceki adımda
başarıyla tamamlandı. Bu doğrulamada commit/push/merge/rebase, Git auth değişikliği,
ortam yeniden oluşturma, kaynak kodu veya dependency/pip değişikliği yapılmadı.
Yalnızca bu rapor güncellendi; Git'te untracked kaldı.

## Ortamlar ve gerçek sürümler

Aktif shell yerine `.venv/bin/python` ve `.venv312/bin/python` yolları açıkça
kullanıldı. Kullanıcının daha önce yeniden oluşturduğu `.venv312` yerinde korundu;
önceki bozuk pip onarımı bu çalışmada tekrar edilmedi.

| Bileşen | `.venv` | `.venv312` |
|---|---|---|
| Python | 3.11.18 | 3.12.16 |
| Mimari | arm64 | arm64 |
| pip | 26.3.1 | 26.2.2 |
| setuptools | 84.2.1 | 84.2.1 |
| Yerel AI paketi | 0.1.0, normal kurulum | 0.1.0, editable kurulum |
| PyTorch | 2.16.0 | 2.16.0 |
| Gymnasium | 1.4.0 | 1.4.0 |
| NumPy | 2.4.6 | 2.4.6 |
| eclipse-sumo | 1.29.0 | 1.29.0 |
| TraCI / sumolib | 1.29.0 / 1.29.0 | 1.29.0 / 1.29.0 |
| pytest | 9.2.0 | 9.2.0 |
| pip check, yeni çalıştırma | Başarılı | Başarılı |

Pyproject runtime/test gereksinimleri ve iki requirements dosyasındaki toplam
22 bildirim, her ortamın kurulu sürümleriyle karşılaştırıldı: tamamı uyumlu.
Eksik dependency bulunmadı; kurulum/güncelleme yapılmadı. `requires-python >=3.11`
bildirimi değiştirilmedi. Python 3.12'nin `-I` izole importu editable AI paketini
mevcut `pekistirmeli-ogrenme/rl_engine/__init__.py` kaynağından buldu. Normal
site-packages kopyasıyla byte karşılaştırması editable kurulum için geçerli bir
kontrol değildir; kurulum biçimi dikkate alınarak import yolu doğrulandı.

Python 3.11 için başlangıç/son paket-sürüm dökümü, `pyvenv.cfg` özeti, temel
interpreter yolu ve kurulu AI kaynakları aynı kaldı. Sistem Python'u, alias ve
shell başlangıç dosyaları değiştirilmedi.

## Test sonuçları: yeni ve geçmiş kanıtların ayrımı

| Çalıştırma | Sonuç | Statü |
|---|---|---|
| Python 3.12.16 tam AI paketi | **263 passed in 13.71s** | Bu görevde yeni çalıştırıldı |
| 3.12 başarısız / skip / warning | **0 / 0 / 0** | `-W error`, test kaldırma/gevşetme yok |
| Python 3.11.18 tam AI paketi | 263 passed in 11.19s; 0 fail/skip/warning | Önceki AI-P4.1 audit sonucu |
| 3.11 bu görevde | Sürüm, dependency/pip check, ortam koruması ve çapraz sürüm negatif yükleme kontrolü | Tam suite tekrar edilmedi |

İstenen komut aynen çalıştırıldı:

```sh
.venv312/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests --capture=tee-sys -W error
```

Mevcut 263 test ortam yaşam döngüsü, Gymnasium checker, durum/normalizasyon,
eylem maskeleri, ödül, bağımsız DQN/Bellman/Huber hesabı, replay, warm-up/schedule,
checkpoint güvenliği, bit eşit CPU resume, validation izolasyonu, seed koruması,
CLI/çıktı ve AI-P4.1 regresyonlarını kapsadı. `tee-sys` çıktısındaki geçersiz
`--device cuda` argparse mesajı beklenen negatif CLI testine aittir; test
başarısızlığı veya warning değildir. Uygulama değişmediğinden 3.11 tam suite'i
tekrar çalıştırmak veya yeni regresyon testi eklemek gerekmedi.

## Runtime, CPU/MPS ve SUMO

- NumPy→Torch dönüşümü, CPU forward/backward ve gerçek optimizer güncellemesi
  mevcut testlerde geçti. CPU hedef ağı/gradient/matematik denetimleri korundu.
- `mps_built=true`, `mps_available=true`. `test_mps_network_forward_and_backward`,
  `test_explicit_mps_agent_action_and_optimizer` ve CPU→MPS resume testi atlanmadan
  geçti. Başka donanım/işletim sistemi için sonuç genellenmez.
- Gymnasium ortamı kurulumu/reset/step ve checker mevcut testlerle doğrulandı.
- TraCI ve sumolib gerçekten `.venv312/lib/python3.12/site-packages/` içinden
  import edildi; ikisinin distribution sürümü 1.29.0.
- Açık `.venv312/bin/sumo --version` çağrısı `Eclipse SUMO sumo 1.29.0` ve Darwin
  arm64 build çıktısı verdi. 3.11/3.12 kurulumlarındaki yerel SUMO binary'leri
  aynı SHA-256 değerine sahip ARM64 Mach-O dosyalarıdır; quarantine niteliği yoktur.
- İlk SUMO sürüm çağrısı 15 saniyede timeout oldu. Launcher incelendi; tek 45 saniye
  limitli tekrar **8.657 saniyede başarılı** oldu. İlk gecikmenin kesin nedeni
  saptanmadı; kalıcı Python/paket uyumsuzluğu doğrulanmadı. Paket, sistem veya
  quarantine ayarı değiştirilmedi. Trafik simülasyonu başlatılmadı.

Torch içeren komutlarda daha önce doğrulanan ARM64 Xbyak sandbox kısıtı için
izinli sandbox dışı yürütme kullanıldı. Bu test çalıştırmasında Xbyak abort'u
oluşmadı; ilk SUMO timeout'u bir test-suite başarısızlığı veya doğrulanmış
sandbox/AI kusuru olarak sunulmaz.

## Python 3.12 sentetik training, checkpoint ve validation

Mevcut `training_synthetic.toml`, `synthetic_factory` ve `Trainer` kullanıldı.
Kurulu paket `/private/tmp` çalışma dizininden çağrıldı. Sonuç kökü:
`/private/tmp/akilli-kavsak-py312-compat-3kag8e2s/`.

| Aşama | Tamamlanan bölüm | Ortam adımı | Adam güncellemesi | Planlı validation |
|---|---|---|---|---|
| İlk çağrı, bölüm bütçesi 2 | 2 | 4 | 3 | 1 |
| Yeni trainer ile aynı sürüm resume | 4 toplam | 8 toplam | 7 toplam | 2 toplam |

Eğitim `.aktrain` ve çıkarım `.akmodel` artifact'ları Python 3.12.16 ile güvenli
olarak açıldı. Replay insertions=8 ve validation seed=200 doğrulandı. Ek validation
çağrısı öncesi/sonrası tam ajan snapshot'ı, global RNG ve progress aynı kaldı.
Aynı 3.12 runtime içindeki kesintisiz 4 bölüm ile 2+2 resume'un bit eşitliği
mevcut testte `rtol=0, atol=0` ile geçti. CPU/MPS arasında bit eşitlik iddiası yoktur.
Bunlar yalnızca mock altyapı kontrolleridir; trafik başarısı sonucu çıkarılmaz.

## Python sürümü uyumsuz checkpoint'lerin güvenli reddi

Tam Python sürümü eşitliği sözleşmesi **korundu**. Training loader yazılım
sürümleri/config/şema uyumunu, inference loader sürüm/candidate uyumunu, agent
restore ayrıca `python_version` eşitliğini denetler. `weights_only=True`
korundu; unrestricted pickle veya compatibility bypass eklenmedi.

Gerçek, güvenilir artifact'larla iki yönde kontrol yapıldı:

| Artifact kaynağı → yükleyen runtime | Training resume | Inference |
|---|---|---|
| Önceki güvenilir 3.11.18 artifact'ı → 3.12.16 | Beklenen CheckpointError | Beklenen CheckpointError |
| Bu görevde oluşturulan 3.12.16 artifact'ı → 3.11.18 | Beklenen CheckpointError | Beklenen CheckpointError |

Training hatası `Incompatible training configuration, schemas, protocol or
software versions`; inference hatası `Incompatible inference metadata` oldu.
Bu retler test başarısızlığı değildir. Her iki yönde canlı ajan/RNG korunmuş ve
reddedilen resume için çıktı dizini oluşturulmamıştır. Güvenli envelope decode
ile uygulama düzeyinde sürüm uyumlu restore farklı işlemlerdir; decode edilebilir
bir dosya resume için otomatik olarak kabul edilmez.

Python'lar arasında resume veya sayısal eşitlik desteklendiği iddia edilmez.
Bir deneyin interpreter ve dependency sürümleri checkpoint ile birlikte sabit
kalmalıdır. Python 3.12'ye geçiş, 3.11 checkpoint'ini devam ettirme garantisi vermez.

## Komutlar, koruma ve Git

Temel komutlar açık interpreter yollarıyla çalıştırıldı:

```sh
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
.venv312/bin/python -m pip --disable-pip-version-check --no-cache-dir check
.venv312/bin/python -I -  # editable paket için izole import yolu kontrolü
.venv312/bin/python -m pytest -c pekistirmeli-ogrenme/pyproject.toml pekistirmeli-ogrenme/tests --capture=tee-sys -W error
.venv312/bin/sumo --version
git diff --check
git status --short --branch --untracked-files=all
```

Runtime ve bounded training kontrolleri `.venv312/bin/python - <<'PY'` ile;
ters yöndeki negatif artifact kontrolü `.venv/bin/python - <<'PY'` ile yürütüldü.
Bu script'ler paket kurmadı veya kaynak dosyası değiştirmedi. Sonuç özetleri
geçici kökte `verification.json` ve `verification311.json` olarak tutulur.

Venv/cache/weights/checkpoint/results dışlamaları doğrulandı. Mevcut yerel
`.git/info/exclude` kuralları `.venv312/` ve `.venv312-broken-*` dizinlerini kapsar;
`.venv312-broken-20261228-104018` yedeği de ignored'dır. Bu kurallar, ortak
`.gitignore` veya Git authentication bu görevde değiştirilmedi.
Yalnızca `docs/AI_PYTHON_COMPATIBILITY_REPORT.md` untracked; kaynak/config/pin
ve paylaşılan dosyalar temizdir. Rapor otomatik commit veya push edilmedi.

## Öneri ve kalan sınırlar

**AI katmanı için ortak entegrasyon adayı olarak Python 3.12.16 önerilir:** aynı
pinlerle yerel Apple Silicon CPU/MPS testleri geçmiştir. Python 3.11.18 desteği
korunur. Ekip genelindeki ortak sürüm kararı diğer modüllerin kontrolleriyle de
eşleştirilmelidir; Windows/Linux veya gerçek üretim SUMO adapteri burada test edilmedi.

Doğrulanmış Python 3.12 AI implementation/dependency uyumsuzluğu veya kalan
kurulum engeli yoktur; hedefli kaynak düzeltmesi gerekmedi. Tam Python sürümü
checkpoint kısıtı bilinçli sınırlamadır. Gerçek şerit/ölçüm/safety/ısınma/advance
ve truncation devam maskesi sözleşmeleri hâlâ ayrı entegrasyon gereksinimleridir.
AI-P4.2, AI-P5, gerçek trafik deneyi veya uzun eğitim başlatılmadı.
