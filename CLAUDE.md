# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Drone Chase Tag — proje bağlamı

İki simüle drone, World Chase Tag (WCT) kurallarıyla engelli bir arenada 1'e 1 ebelemece oynuyor ve
self-play RL ile oynamayı sıfırdan öğreniyor. Derin Öğrenme dersi projesi (Hasan Saygılı, bireysel, Rota 2).
Proposal teslim edildi: `docs/proposal.pdf`. Ders şartları: `docs/DL_Project_Hand-Out.pdf`.
Repo public (github.com/HasaNSaygili/DroneChaseTag): bu ikisi ve `paper/proposal.tex` (öğrenci no.) sadece
yerelde, `.gitignore`'da. Commit e-postası GitHub noreply adresi (yerel git config). Public'e kişisel bilgi koyma.

## Kullanıcıyla çalışma
- Türkçe, kısa ve sohbet havasında yaz. Uzun dosya/rapor sevmiyor; açıklamaları sohbette ver.
- Amaç RL'i **öğrenmek**. Yeni bir kavram (PPO, GAE, self-play, PFSP...) koda girerken 2–3 cümleyle ne
  olduğunu ve neden gerektiğini anlat. Kodu açıklamalı yaz, sihirli kısım bırakma.
- Kararı kullanıcıya ait olan şeyleri (kurallar, ablasyon seçimi, kapsam) değiştirmeden önce sor.
- Önemli bir karar alındığında veya ayar değiştiğinde, oturum sonunda **Mevcut durum** bölümünü güncelle.

## Takvim (sabit)
| Tarih | İş |
|---|---|
| 13–22 Kasım | Oyun ortamı (arena, engeller, kurallar, görüş hattı) + elle yazılmış rakipler |
| 23 Kasım–6 Aralık | Elle yazılmış kaçana karşı PPO kovalayan; boş arenada self-play (doğrulama) |
| 7–18 Aralık | Engellerle self-play + rakip havuzu (ara sunum gündemde değil, bkz. Mevcut durum) |
| 19 Aralık–teslim | Ablasyonlar, taktik analizi, videolar; 4 sayfa IEEE makale + kod (finaller 21 Aralık'ta başlıyor) |

Final makalesinde **en az bir ablasyon** zorunlu. Not ağırlığı %25.

## Hesap
- Eğitim **sadece Colab Pro (A100, yüksek RAM)**. Yerel bilgisayar Windows, 4 GB GPU: eğitim için değil.
- Kod bir Python paketi olarak yazılsın; Colab notebook'u repoyu `git clone` edip import etsin
  (bkz. `.claude/skills/colab-run`). Her şey önce CPU'da küçük boyutla test edilir, sonra Colab'a gider.

## Teknik yığın
- JAX + **Crazyflow 0.4.0 (sürüm sabit)**, PPO PureJaxRL tarzında (tek dosya, her şey `jit`/`scan` içinde).
- Crazyflow API notları (belgeler eski, bunlar 0.4.0'da doğrulandı):
  - `from crazyflow.sim import Sim, Dynamics` (`Physics` değil); `dynamics=` argümanı.
  - `Control.state` komutu 16 boyutlu: pos 0:3, vel 3:6, acc 6:9, quat xyzw 9:13 (**index 12 = w = 1**, yoksa NaN), rates 13:16.
  - Saf/jit uyumlu fonksiyonlar: `sim._step(data, n_steps)`, `sim._reset(data, sim.default_data, mask)`,
    `crazyflow.sim.functional.state_control(data, cmd)`. Durum: `data.states.pos/vel` (n_worlds, n_drones, 3).
  - Dinamik: önce `Dynamics.so_rpy` (soyutlanmış, hızlı), sonra `first_principles` + CTBR.
  - Drone–drone teması fizikte yok: ebeleme/çarpma mesafe kontrolüyle bizim kodda.
  - Crazyflow `SCIPY_ARRAY_API=1` ister; `chase_tag/__init__.py` bunu SciPy'den önce ayarlıyor.
  - Varsayılan drone `cf21B_500` (Crazyflie 2.1 Brushless, model 43 g); seçenekler: cf2x_L250/P250/T350, hb_x500.
  - Kontrolcünün itki modeli simdeki drone'la uyuşmuyor (gerçek firmware gibi): hedef = "konum + v·dt"
    verilirse integral terimi çalışmıyor, drone sıfır komutta 0,21 m/s ile yükseliyor. Çözüm (env.py):
    **tasmalı sanal hedef nokta**, LEASH = 0,1 m. Ölçüm: havada ≤ 8 cm sapma, 2 m/s'ye 0,3–0,4 s, fren 0,4 m,
    anlık tepe ~2,6 m/s ama 1 s'de en uzun yol düz uçuşla 2,09 m (hileler daha kısa). İvme sınırı denendi,
    sömürüyü azaltmadı, freni uzattı → kullanılmadı.

## Oyun kuralları v1 (değiştirmeden önce sor)
- Arena 6×6×2 m; zemin, tavan, duvarlar sınır. Süre 20 s, kontrol 50 Hz (1000 adım), fizik 500 Hz.
- Ebeleme: merkezler arası < 0,3 m. Kaçan 20 s dayanırsa kazanır. Puanı sadece kaçış getirir.
- Engele ya da sınıra değen **kaybeder, rakibi kazanır** (WCT: sahadan çıkan kaybeder).
- Eşit azami hız (2 m/s başlangıç). Görüş 360°: aradaki doğru parçasında engel yoksa rakip görülür;
  görünmezse son görülen konum + görünmeme süresi.
- Başlangıç: karşı köşeler, ~1 m yükseklik. Roller için iki ayrı ağ (kovalayan, kaçan).
- Ödül (kovalayan, kaçan): ebeleme (+1, −1); süre doldu (−1, +1); kaçan çarptı (+1, −1−c); kovalayan
  çarptı (−1−c, +1); ikisi çarptı (−1−c, −1−c). c = ek çarpma cezası (0,5). Küçük ipuçları: kovalayana
  yaklaşma, kaçana hayatta kalma (çok küçük).
- Engeller kutu ve dikey silindir; her biri sadece z aralığıyla tanımlı. Türler: tam boy (0→2), alçak
  (0→0,6–1,0; üstünden geçilir), sarkan (0,7–1,0→2; altından geçilir, WCT "threading"), havada duran
  platform (alt 0,6–1,0, kalınlık 0,2–0,5; ince ayaklı platformların basitleştirmesi).
- Aşamalar birikimli (karar 2026-11-15): (1) tam boy → (2) + alçak → (3) + sarkan + havada = nihai karışık.
- Değerlendirme maçı: 16 kovalamaca, kazanan bir sonraki turda kaçan olur (WCT formatı).

## Yöntem kararları (literatürden; ayrıntı `docs/literatur_notlari.md`)
- Gözlem: kendi konum/hız, rakibin (son görülen) göreli konumu, görünürlük bayrağı, ışın mesafeleri
  (16 yatay + yukarı/aşağı), kalan süre. Sonra: rakip geçmiş penceresi ya da GRU.
- Asimetrik critic: actor maskeli gözlemi, critic tam durumu görür.
- Self-play: taraflar sırayla eğitilir, eşik geçilince sıra değişir; rakip havuzu, maçların %50'si en
  son rakiple, %50'si PFSP ağırlığı (1−x)² ile.
- Müfredat: başarı oranı 0,5–0,9 olan arenalar; gerekirse ebeleme yarıçapı büyük başlayıp 0,3'e iner.
- Arenalar **önceden üretilir** (karar 2026-11-15): NumPy ile binlerce düzen üretilir, ızgarada BFS ile
  bağlantılılık kontrol edilir (kapalı cep olmasın, geçitler drone'un sığacağı genişlikte), geçenler dosyaya
  kaydedilir; JAX eğitimde sadece indeks seçer. Bir kısmı test için ayrılır (eğitimde hiç görülmez).
  Neden JAX içinde değil: "tutana kadar yeniden üret" döngüsü jit/sabit boyutla zor ve yavaş.
- Baseline: elle yazılmış kovalayan/kaçan + engelsiz eğitilmiş politika.
- Metrikler: kaçış oranı, sansürlü yakalama süresi, çarpma türleri, engel yoğunluğuna göre; Elo
  (round-robin, çift başına çok maç); taktik metrikleri (WCT sözlüğü tablosu notlarda, bölüm 10).
- Ablasyon önceliği: (1) havuz vs naive self-play, (2) maskeli vs tam gözlem, (3) engelli vs engelsiz
  eğitim, (4) seyrek vs yoğun ödül, (5) MLP vs GRU, (6) hız komutu vs CTBR, (7) çarpmada rakip 0 alır,
  (8) görüş hattı merkezden merkeze vs çok noktalı (rakip kürenin merkezi + yüzeyde 6 nokta; biri açıksa görünür).

## Mevcut durum
Burada sadece **kararlar ve geçerli ayarlar** var. Deney sayıları burada yok: her koşunun ayarı ve sonucu
`experiments/LOG.md`'de (parantezdeki koşu adıyla ara). Ertelenen işler `eksik.md`'de (biri yapılınca oradan
silinir, sonucu LOG'a yazılır).

### Nerede kaldık (2026-12-11)
- Sıra (kullanıcı isteği 2026-11-21): (1) boş arena temeli ✅ (`sweep-base-empty`) → (2) boş arena self-play ✅ →
  (3) engelli temel ✅ (`sweep-base-faz1`) → (4) engelli self-play ✅ → (5) seed tekrarları ✅ ve ablasyon 1
  (havuzlu / havuzsuz) eğitimleri ✅ (`sweep-seeds-nopool`) → (6) anlatım sayfası ✅ ve makale taslağı ✅ (aşağıda) →
  (7) `eksik.md`'deki testler YAPILMAYACAK (kullanıcı kararı 2026-12-28: hocaya sunum 29–30 Aralık); makalede sınırlılık
  olarak yazıldı, `TODO` kalmadı. Makale Overleaf'te derlendi: tam 4 sayfa (2026-12-30), README eklendi. Sırada: sunum, teslim.
- **Anlatım sayfası** (hocaya bireysel anlatım): `docs/anlatim/index.html`, çevrimdışı da açılır; veri `build_data.py` ile
  üretilir. Yayını: claude.ai artifact 1avzWt9PTtFa2rpGhCGmzo (özel). "Konuşma notları" düğmesi sadece anlatan için.
- **Makale:** `paper/final.tex` (İngilizce, 4 sayfa; burada LaTeX yok, Overleaf'te derleniyor), şekiller ve tablo
  sayıları `scripts/paper_figures.py`. Öğrenci numarası sadece teslim kopyasına (Overleaf'te) eklenir.
- **Ara sunum gündemde değil** (kullanıcı kararı 2026-12-10). Kullanıcı kendisi açmadıkça önerme, hatırlatma.
- **Ortak ayar (karar 2026-12-10, iki arenada aynı):** `anchor_blocks=2` + `evader_min_std=0.1` → `sp-empty-anchor2-floor-s0/1/2`,
  `sp-faz1-anchor2-floor-s0/1/2`. Elo hepsinde var; unutma testi ve davranış kontrolü sadece s0'larda (`eval-*`, `watch-*`).
- Engelsiz kıyas noktası (karar 2026-12-10): `sp-empty-anchor2-floor`; engelli karşılığı `sp-faz1-anchor2-floor`
  (aynı ayar, tek fark engeller; üç seed birlikte). Eski kıyas noktası `sp-empty-fix2-s0` artık kullanılmıyor (çapa öncesi).

### Seed tekrarları ve ablasyon 1'den çıkanlar (2026-12-10, `sweep-seeds-nopool`)
- **Tek seed'le sonuç yazılmaz.** Boş arenada sonuç seed'e çok bağlı; ayar seçerken yapılan tek seed'lik karşılaştırmalar
  (çapa payı, alt sınır) zayıf kanıttır, makalede öyle yazılır.
- "Engeller kovalayana yarıyor" GÖSTERİLEMEDİ: sunuma ve makaleye yazılmaz. Aday bulgu: engelli arenada sonuç seed'ler
  arasında tutarlı, boş arenada değil (3'er seed, sonradan fark edildi).
- Çapa boş arenada kaçanın unutmasını her seed'de önlemiyor: "unutma çözüldü" yazılmaz.
- Ablasyon 1: **çapa açıkken** havuzun ek katkısı ölçülemedi. Çapasız havuz etkisi test edilmedi.
- Elo puanları koşular arasında karşılaştırılmaz (her koşunun ortalaması 1000). Koşular arası için ortak ajana
  (kovalayan_0 / kaçan_0) karşı kazanma oranı ya da çapraz turnuva kullanılır.

### Geçerli self-play ayarları
Koddaki varsayılanlar eski koşular tekrar üretilebilsin diye eski değerlerde duruyor (ör. `lr=3e-4`,
`anchor_blocks=0`); geçerli değerler notebook'taki `RUNS` config'iyle verilir:
- Taraflar sırayla eğitilir. Sıra değişimi: EN SON rakibe karşı kazanma ≥ %60, en az 20 M, en fazla 100 M adım.
  Kazanma oranı **ayrı kontrol maçlarıyla** ölçülür (4096 maç baştan sona, her 5 M adımda; 2026-11-21). Eski ölçü
  (son 5 turda biten eğitim maçları) senkron başlangıç yüzünden kaçanın oranını şişiriyordu; fix2 öncesi sp-* oranları buna tabi.
- 8 blok: en son rakip + PFSP (1−x)² + çapa. Havuzda sadece öğrenen politikalar. WCT kuralı. SABİT öğrenme oranı.
- `lr=1e-4`, `warmup_steps=100`: kovalayan çöküşünün sebebi aşırı büyük PPO güncellemeleriydi. `target_kl` denendi,
  Adam momentumuyla kötü etkileşti, kullanılmıyor (`sp-*-kl-s0`, `sp-*-lr1e4-s0`).
- `ent_coef=0.001` (0–0,002 iyi, ≥ 0,004 zararlı: `sweep-ent-chaser-faz1`). Kaçana ayrı entropi bonusu etkisiz (`sp-faz1-event-s0`).
- `evader_init_std=0.2`: self-play başında kaçanın keşfi çöküyordu (`sp-faz1-evstd-s0`).
- `evader_min_std=0.1` (2026-11-23): kaçanın std'sine alt sınır. Boş arenada dengeyi düzeltti; engelli arenada fayda
  sağlamadı, kaçanı biraz zayıflattı (tek seed). Bilerek iki arenada da tutuluyor: engelli/engelsiz karşılaştırmasında
  tek fark engeller olsun (`sp-*-anchor*-floor-s0`, `eval-sp-*-anchor2-floor-s0`).
- `anchor_blocks=2` (çapa, 2026-11-22/23): 8 bloğun son 2'si hep elle yazılmış rakiple oynar (kovalayan öğrenirken
  OPEN, kaçan öğrenirken elle yazılmış kovalayan). Çapa maçında rakip çarpması ödülsüz (`anchor_opp_crash_reward=0`).
  Çapa blokları PFSP'ye girmez; kontrol maçları ve Elo değişmez. Neden: unutma (aşağıda). 1/8 çapa yetmedi.
  Ödünleşim: çapa payı arttıkça kaçan elle yazılmış rakibi korur ama öğrenilmiş rakiplere karşı biraz zayıflar.
- Başlangıç havuzu = temel ajanlar: boş arenada `ppo-chaser-empty-fix-s0` / `ppo-evader-empty-fix-s0`, engelli
  arenada `ppo-chaser-faz1-long` / `ppo-evader-faz1-long-s0`.

### Temel (tek taraflı) eğitim kararları
- Engelli temel koşular 1,5 milyar adım: 500 M'lik koşularda lr 0'a inip öğrenmeyi kesiyordu. Darboğaz görüş/hafıza
  değil, eğitim süresiydi; GRU şimdilik gerekmiyor, ablasyon 5 olarak kalır (`sweep-obs-chaser-faz1`).
- Engelli temel ajanlar **sıfırdan** eğitilir, boş arena ajanından devam ettirilmez (karar 2026-11-21: engelli/engelsiz
  karşılaştırmasını temiz tutar). Eski `ppo-chaser-faz1-s0` / `ppo-evader-faz1-s0` notebook'ları geçersiz.
- Elle yazılmış kaçana karşı WCT kuralıyla (opp_crash_reward=1) reward hacking: kovalayan OPEN'ı dikey rezonansla
  yere düşürmeyi öğrendi (`ppo-chaser-empty-s0`). Doğrulama koşuları opp_crash_reward=0 ile yapıldı.
- `sweep-base-faz1` kaçan s2 hiç öğrenemedi (seyrek ödülde keşif şansa bağlı); olduğu gibi bırakıldı (kullanıcı
  kararı), raporda "3 seed'in 2'si". Self-play başlangıcı kaçan s0.

### Bilinen tuzaklar
- **Doyma kusuru (2026-11-20):** aktörün eylem ortalaması sınırsızdı, ortam 1'e kırptığı için öğrenme duruyordu.
  Düzeltme: `ppo.actor_dist` ortalamayı tanh ile sınırlar (`squash_mean=True`, varsayılan). 1–6 numaralı koşuların
  politikaları doymuş; onları squash'lı koda başlangıç olarak VERME. Eski koşular `squash_mean` anahtarı olmadan,
  False ile değerlendirilir (watch_policy bunu yapıyor). Tanı: `scripts/check_saturation.py`.
- **Unutma (2026-11-22):** self-play ajanları elle yazılmış rakiplere karşı çöküyor; Elo bunu görmez çünkü sadece
  havuzun içini ölçüyor (`forget-empty`). Bu yüzden her self-play koşusunun standart değerlendirmesi: Elo + unutma
  testi (`scripts/vs_scripted.py`, gürültüsüz ve olasılıklı) + kovalayanlar için görülmemiş rakip `open_mem` (hafızalı OPEN).
- Elle yazılmış kovalayan yavaş: ona karşı eğitilen kaçan koşuları çok daha uzun sürer (`sweep-base-faz1`).
- Sensör kör noktası yok (`diag-rays`).
- **MuJoCo sürümü sabit değil:** Colab en yenisini kurar. 4.1 ortografik kamerada fovy'yi derece sayıyor (önce metreydi);
  `viewer.ortho_fovy` iki sürümü de karşılar (`tests/test_viewer.py`). 2026-12-10'dan önceki `watch-*-floor` videolarında
  üstten görünüm bozuk.
- **Unutma testi oranları yanlı:** `vs_scripted.py` 40 s'lik pencerede yarım kalan maçları saymıyor, uzun maçlar eksik
  sayılıyor (bkz. `eksik.md`). Koşular arası karşılaştırma için uygun, makaleye mutlak sayı olarak girmez.

### Taktik bulguları (karar 2026-11-22: HATA DEĞİL, bulgu olarak raporlanır, kural değişmiyor)
- Çapasız: kaçan sınırı sığınak yapıyor (boş arenada zemine, engelli arenada tavana yapışıp son anda yana kaçıyor);
  kovalayan sınıra belli bir mesafeden fazla yaklaşmıyor, ıskalıyor. Engeller kullanılmıyor (`near-miss-*`).
- Çapalı: sınır sığınağı büyük ölçüde bırakıldı. İki arenada da uzun süren maçlarda kaçan yaklaşık sabit bir noktada
  **dikey daire** çiziyor; engelin çevresinde DÖNMÜYOR (Kasım'daki 'Benny Hill' yorumu yanlıştı, 2026-12-10'da
  düzeltildi). Engeller yakın kovalamada siper olarak kullanılmıyor (`watch-*-anchor*`).
- Sınırlılık: simülatörde zemin/tavan etkisi muhtemelen yok → makalede yazılacak.

### Araçlar ve diğer kararlar
- **Ağır hesaplar Colab'da:** Elo, unutma testi, analiz, video yerelde CPU'da KOŞULMAZ; notebook hazırlanır
  (`eval-<koşu>`, `watch-<koşu>`), kullanıcı koşar.
- Elo (`eval.py` + `scripts/elo.py`): round-robin, her kovalayan sürümü × her kaçan sürümü, çift başına 256 maç baştan
  sona, iki taraf olasılıklı (`--deterministic` seçeneği var), görülmemiş arenalar (seed + 999); puan Bradley–Terry
  (en çok olabilirlik, sanal yarım maç önseli, ortalama 1000). Çıktı `<koşu>/elo/`.
- Elle yazılmış rakipler: kovalayan = harita bilir, rakibi görüş hattıyla görür, ızgarada en kısa yol (dalga yayılımı),
  kaybedince tahmin + rastgele arama. Kaçan = OPEN'ın kodundaki potansiyel alan (literatür notları bölüm 5); `open_mem`
  hafızalı sürümü. İkisinin üstünde gecikme bilen fren filtresi (TAU 0,15 s, a 3 m/s²). OPEN kaçanı engellerden
  faydalanamıyor (saklanmıyor). CPU ön sonucu (32 arena, 1500 adım, faz 1; LOG'da kaydı yok, duman testi): ebeleme
  %89 / %90 / %82, kaçan çarptı %0 / %8 / %12 (0 / 4 / 8 engel).
- Eski prototip (`drone_chase_tag_baslangic/handoff/src/chase_tag_prototype.py`, git'e girmiyor) sadece referans;
  sorunları (başlangıcın engele düşmesi, bağlantılılık, aramasız kovalayan, silindir yok) yeni kodda çözüldü.
- Ara rapor sunumu (16 slayt, Türkçe): claude.ai artifact PiPxbcF9gQQyD67yDuMcwh; eğriler `scripts/plot_curves.py` ile.

### Açık konular
- Literatür notlarındaki KTH bölümünde p\_old = 0,75 ve PPO tablosu makalede bulunamadı (repo 404); makaleye
  oradan sayı aktarılmadan kontrol edilmeli.
- Arena yoğunluğu: 8 engel alanın sadece %10–15'ini kaplıyor (seyrek). Kaplama oranıyla ayarlama ve faz 3'te tam boy
  payını artırma fikri var; maçları izledikten sonra karar verilecek.

## Komutlar
Yerel ortam: `.venv` (Python 3.12, `pip install -e ".[dev]"`). Repo kökünden, PowerShell:
```powershell
.venv\Scripts\python.exe -m pytest tests                          # bütün testler (CPU, küçük boyut)
.venv\Scripts\python.exe -m pytest tests/test_env.py -k <isim>    # tek dosya / tek test
.venv\Scripts\python.exe scripts/selfplay.py --name test --small  # CPU duman testi (train.py de aynı)
#   --set alan=değer ...  → config alanını değiştirir;  --no-resume → checkpoint'ten devam etmez
python scripts/archive_notebook.py <koşu>:<nb_commit>:<kod_commit>[:<şablon>]   # koşu notebook'u üret
```
`archive_notebook.py`'nin şablonu varsayılan `notebooks/train.ipynb`. Değerlendirme, izleme ve tarama için dördüncü
kısım ŞART: `notebooks/eval.ipynb` (`eval-<koşu>`), `notebooks/watch.ipynb` (`watch-<koşu>`), `notebooks/sweep.ipynb`.

## Mimari (birkaç dosyayı okumadan görünmeyen kısım)
- Bağımlılık sırası: `rules.py` (bütün kural sabitleri, tek yer) → `arenas.py` (NumPy, eğitimden önce üretim +
  bağlantılılık) → `geometry.py` (ışın, görüş hattı, çarpma; TEK nokta / TEK arena için yazılı, çoğaltma `jax.vmap` ile)
  → `env.py` (Crazyflow + WCT kuralları, binlerce arena aynı anda) → `ppo.py` → `selfplay.py` → `eval.py`.
- `ppo.py`: `make_update(cfg, env, me, opponent, reward_adjust)` bir rolü sabit bir rakibe karşı eğitir;
  `make_opponent(name)` elle yazılmış rakipleri isimle verir (`open`, `open_mem`, `scripted_chaser`).
- `selfplay.py`: `SelfPlayConfig` + `train_selfplay`. Rakip = `make_pool_opponent`: dünyalar `n_blocks` bloğa
  bölünür, her blok bir havuz ağıyla, son `anchor_blocks` blok elle yazılmış rakiple oynar; çapa ödülü
  `anchor_reward_adjust` ile değişir. Rol başına PPO ayarı `role_ppo_cfg`.
- `play.py`: ortak politika arayüzü `policy(env_state, mem, key) -> (actions (n, 2, 3), mem)`; ağlar da elle yazılmış
  rakipler de buna uyar, böylece değerlendirme ve video kodu ikisi için aynı. `viewer.py` kaydedilmiş maçı MuJoCo'da oynatır.
- `scripts/` ince komut satırı sarmalayıcıları; `notebooks/` şablonlar (`train`, `sweep`, `eval`, `watch`, `speedtest`)
  ve `runs/` altında koşu başına sabitlenmiş kopyalar.

## Klasör yapısı
```
src/chase_tag/   env.py (kurallar+ortam)  geometry.py  scripted.py  ppo.py  selfplay.py  eval.py
tests/           CPU'da küçük boyutlu testler (pytest)
notebooks/       Colab notebook'ları (repoyu clone edip src'yi import eder)
experiments/     LOG.md (her koşu bir satır) + koşu klasörleri
paper/           IEEEtran.cls, proposal.tex, final makale
docs/            proposal, ders dokümanı, literatür notları, proje_rehberi.md (projeye baştan bakış)
eksik.md         ertelenen işler
```

## Koşu arşivi (teslim için)
- Her Colab koşusunun KENDİ notebook'u `notebooks/runs/<koşu>.ipynb`; koşudan ÖNCE oluşturulur ve kullanıcı
  koşuyu ondan başlatır (kullanıcı isteği, 2026-11-19). `python scripts/archive_notebook.py <koşu>:<nb_commit>:<kod_commit>`
  şablondan (`notebooks/train.ipynb`, `RUNS` listesi büyür; diğer şablonlar için bkz. Komutlar) üretir, kodu commit'e
  sabitler ve `notebooks/README.md`'deki Colab link listesini günceller. Kullanıcıya hep runs/ altındaki linki ver.
- Koşunun küçük dosyaları (config, log, metrics, eval, grafik, son politika) notebook'un Arşiv hücresiyle
  zip olarak iner → `experiments/<koşu>/` altına konup commit'lenir. Çıktılı notebook (Colab'dan indirilen)
  varsa `notebooks/runs/<koşu>_ciktili.ipynb`.

## Dürüstlük kuralları
- Sonuçlar sadece simülasyonda; algılama ideal (konum + görüş maskesi). Makalede sınırlılık olarak yaz.
- Sayı uydurma: her tablo/grafik bir koşuya (`experiments/LOG.md`) dayanmalı.
