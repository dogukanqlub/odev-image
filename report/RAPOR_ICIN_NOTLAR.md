# Rapor ve sunum için notlar (güncel koşular)

KTÜ şablonuna uygun Word gövdesi için **`report/RAPOR_GOVD_WORD.md`**; teslim adımları **`report/RAPOR_KTÜ_ADIMLAR.md`**.

Üst düzey literatür/diyagram taslağı: `RAPOR_TASLAK.md`.

## Tamamlanan tam deney (ana sonuç)

**Komut (üretilmiş karşılaştırma):**

```bash
.venv/bin/python main.py --compare --epochs 50 --seed 1 --batch-size 128 --auto-resume --workers 0 --plot --device cpu
```

Önce uzun süren eğitim `main.py ... --epochs 50 ... --auto-resume --workers 0` ile yapılmıştı; yukarıdaki satır **`--plot` için `curves.png` üretimi** dahil yeniden özeti doğrular (checkpoint yüklü olduğundan süre yeniden dolu eğitime göre daha kısadır; metrikler aynı protokolle tutarlıdır).

### Protokol (rapora yazılacak kısaltma)

| Alan | Değer |
|------|--------|
| Veri | CIFAR-10 (`./data`; train 50 000 / test 10 000 görüntü) |
| Girdi | Tam epoch; `--max-*` sıfır (tüm batch’ler) |
| Batch | 128 |
| Epoch | 50 |
| Seed | 1 |
| Optimizasyon | AdamW; `lr=0.001`; `weight_decay=5×10⁻⁴` |
| Öğrenme oranı | Kosinüs anneal (`CosineAnnealingLR`, T_max = epoch sayısı) |
| Ölçü | Her epoch sonra test doğruluğu/kayıpı; özet için en iyi test doğruluğu + son epoch test |
| Çalıştırma ortamı | CPU (`--device cpu`); `workers 0` (macOS DataLoader için güvenli) |

### Ana sonuç tablosu (Word’e kopyala)

Kaynak: `results/comparison.csv` (son koşu).

| Model | Seed | Epoch | Batch | lr | Parametre | En iyi test doğr. | Son epoch test doğr. | Eğitim süresi (sn) |
|-------|------|-------|-------|-----|-----------|-------------------|----------------------|--------------------|
| baseline | 1 | 50 | 128 | 0.001 | 373 834 | 0.851 (%85.10) | 0.8485 (%84.85) | ≈ 5119.5 (~85 dk) |
| bnn | 1 | 50 | 128 | 0.001 | 373 834 | 0.7765 (%77.65) | 0.7703 (%77.03) | ≈ 3862.9 (~64 dk) |
| hybrid | 1 | 50 | 128 | 0.001 | 373 834 | 0.8341 (%83.41) | 0.8341 (%83.41) | ≈ 3860.0 (~64 dk) |

### Ek tablo (isteğe bağlı — son epoch test kaybı)

Kaynak: `results/compare_<model>_seed1/summary.json` → `final_test_loss`.

| Model | Son epoch test kaybı (cross-entropy) |
|-------|--------------------------------------|
| baseline | ≈ 0.437 |
| bnn | ≈ 0.665 |
| hybrid | ≈ 0.495 |

### Rapor metni için kısa yorum (düzenleyerek kullan)

Aynı protokol ve parametre sayısı (**373 834**) altında **baseline** en yüksek test doğruluğuna ulaşmıştır (en iyi **%85.10**, son epoch **%84.85**). Tüm konvolüsyon bloklarında ikili ağırlıklı **BNN** yapılandırması test doğruluğunda belirgin düşüş göstermiştir (en iyi **%77.65**). **Hibrit** mimari (ilk blok float, derin bloklar ikili ağırlık) BNN’ye göre belirgin iyileşme sağlamış, baseline’a ise daha yakın ancak hâlâ altında bir performans vermiştir (en iyi ve son epoch **%83.41**). Kayıp tarafında BNN’nin son test kaybının daha yüksek olduğu (`summary.json`) gözlenmiştir.

## Üretilen dosyalar (teslim/sunum dosya listesi)

| İçerik | Yol |
|--------|-----|
| Birleştirilmiş özet (CSV) | `results/comparison.csv` |
| Birleştirilmiş özet (JSON) | `results/comparison_summary.json` |
| Model bazlı özet | `results/compare_baseline_seed1/summary.json`, `compare_bnn_seed1/`, `compare_hybrid_seed1/` |
| Epoch dizisi | aynı klasörlerde `history.csv` |
| Öğrenme eğrisi grafikleri | `results/compare_*_seed1/curves.png` (üç adet) |
| Log (isteğe bağlı) | `results/train_compare_seed1.log` (varsa önceki koşuya ait) |

## Sunumda kısa demo (tam CIFAR değil)

```bash
.venv/bin/python main.py --compare --epochs 2 --seed 1 --batch-size 128 --workers 0 --max-train-batches 80 --max-test-batches 40
```

Sadece eğri üretimi (tam eğitim zaten yapılmışsa): yukarıdaki tam `--compare ... --epochs 50 ... --plot` satırını kullanır.

## Teslim öncesi kontrol

- [x] `comparison.csv` üç model satırını içeriyor.
- [x] Üç `curves.png` mevcut.
- [ ] `RAPOR_TASLAK.md` içinde § 1.1.3 metni bu tablodaki protokolle aynı terimleri kullanıyor.
- [ ] Sunumda hızlı demo komutu bir kez denendi.
