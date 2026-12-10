# Eksikler

Ertelenen işler. Biri yapılınca buradan silinir, sonucu `experiments/LOG.md`'ye yazılır.

## Değerlendirme

- [ ] **Unutma testini tamamlanan maçlarla ölç** (`scripts/vs_scripted.py`). Şu an her dünya 40 s oynuyor ve süre
  dolduğunda yarım kalan maç sayılmıyor; uzun maçlar eksik temsil edildiği için "süre doldu" oranı düşük çıkıyor
  (2026-12-10 kaba hesap: engelli kaçanlarda ~5–8 puan). Boş arenada maçlar tam 20 s sürdüğünde etki yok. Çözüm:
  Elo'daki gibi dünya başına sabit sayıda maçı sonuna kadar oynat. Makaleye bu oranlar girmeden önce yapılmalı;
  karşılaştırılacak bütün koşular yeniden test edilmeli: `sp-empty-anchor2-floor`, `sp-faz1-anchor2-floor` ve
  `abl-nopool-faz1`, üçer seed. Son yedi koşuda (`sweep-seeds-nopool`) bu test ve görülmemiş rakip `open_mem`
  hiç koşulmadı.
- [ ] **Havuzlu ve havuzsuz ajanları birbirine karşı oynat** (ablasyon 1'in doğrudan testi). Şu an Elo her koşunun kendi
  içinde hesaplandı, iki grubun ajanları hiç karşılaşmadı. Aynı seed'in iki koşusu aynı test arenalarında: havuzlu
  kovalayan vs havuzsuz kaçan ve tersi. `scripts/elo.py` tek koşu alıyor, küçük bir ekleme gerekir; turnuva L4'te
  koşu başına ~1 dk sürdü, yani ucuz.
