# Eksikler

Ertelenen işler. Biri yapılınca buradan silinir, sonucu `experiments/LOG.md`'ye yazılır.

## Boş arena (engelsiz)

- [ ] **Self-play'i 2 seed daha koş** (ortak ayar, `sp-empty-anchor2-floor`, seed 1 ve 2) ve her birine Elo turnuvası yap.
  Neden: şu an tek koşu var (`sp-empty-anchor2-floor-s0`). Engelli–engelsiz karşılaştırması (ablasyon 3) tek koşuya karşı
  tek koşuyla zayıf kalır, fark şans eseri olabilir. Maliyet: `sp-empty-anchor2-floor-s0` 127 dk sürdü
  (çapa maçlarında elle yazılmış kovalayan yavaş); eval Colab'da.

## Değerlendirme

- [ ] **Unutma testini tamamlanan maçlarla ölç** (`scripts/vs_scripted.py`). Şu an her dünya 40 s oynuyor ve süre
  dolduğunda yarım kalan maç sayılmıyor; uzun maçlar eksik temsil edildiği için "süre doldu" oranı düşük çıkıyor
  (2026-12-10 kaba hesap: engelli kaçanlarda ~5–8 puan). Boş arenada maçlar tam 20 s sürdüğünde etki yok. Çözüm:
  Elo'daki gibi dünya başına sabit sayıda maçı sonuna kadar oynat. Makaleye bu oranlar girmeden önce yapılmalı;
  karşılaştırılacak bütün koşular yeniden test edilmeli.
