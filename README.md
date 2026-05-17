# CIFAR-10: tam hassasiyetli CNN ve ikili ağırlıklı CNN karşılaştırması

PyTorch ile CIFAR-10 üzerinde üç yapı eğitilir: **baseline** (float32 konvolüsyon), **bnn** (konvolüsyon ağırlıkları için işaret STE ile ikili ağırlık), **hybrid** (ilk blok float32, derin bloklar ikili ağırlık).

## Kurulum

Proje kökünde sanal ortam:

```bash
cd /path/to/odev-image
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

İlk çalıştırmada CIFAR-10 `./data` altına indirilir.

Hızlı doğrulama (tam veri kümesi değildir; `--max-*` sıfır yapılınca tam epoch kullanılır):

```bash
.venv/bin/python main.py --compare --epochs 1 --max-train-batches 30 --max-test-batches 15 --workers 0
```

## Tek model

```bash
python main.py --model baseline --epochs 50 --batch-size 128 --run-name exp1
python main.py --model bnn --epochs 50 --lr 3e-4
python main.py --model hybrid --epochs 50
```

## Karşılaştırma (baseline + bnn + hybrid)

Aynı epoch, batch, öğrenme oranı ve seed ile sırayla üçünü çalıştırır; `results/comparison.csv` ve her koşu için `results/compare_<model>_seed*/` oluşturur.

```bash
python main.py --compare --epochs 50 --seed 42
```

Öğrenme eğrileri için:

```bash
python main.py --compare --epochs 50 --plot
```

## Çıktılar

- `results/<run_tag>/history.csv`: epoch bazlı train/test doğruluğu ve kayıp
- `results/<run_tag>/summary.json`: en iyi test doğruluğu, parametre sayısı, duvar saati süresi
- `--plot`: `results/<run_tag>/curves.png`

## Tekrarlanabilirlik

`--seed` varsayılan 42; `utils.set_seed` NumPy ve PyTorch için tohumlar ve CUDNN deterministic modunu açar.

## Donanım

`--device cuda` veya `cpu`; boş bırakılırsa CUDA varsa GPU kullanılır.

## Checkpoint ve kesintiden sonra devam

Her koşunun klasöründe (`results/<run_tag>/`) her tamamlanan epoch sonunda **`checkpoint.pt`** yazılır (model, optimizer, scheduler, geçmiş epoch sayısı).

- **`--auto-resume`**: Aynı klasörde `checkpoint.pt` varsa ve **kaydettiği toplam epoch sayısı** (`epochs` alanı) ile komuttaki **`--epochs` aynıysa**, kaldığı epoch’tan devam eder; uyuşmuyorsa checkpoint **yok sayılır** ve o model sıfırdan eğitilir (`skipping incompatible checkpoint ...` çıktısı).
- **`--resume /path/to.pt`**: Tek model koşusunda açıkça dosya gösterir (`--compare` ile birlikte kullanılmaz).
- **`--compare`** sırası: **baseline → bnn → hybrid**. İkinci model eğitimi `epoch 1/50` ile başlıyorsa bu, genelde **bir önceki model bitti** ve bu modelde geçerli resume olmadığı için **normal**dir; sonsuz döngü değildir.
- **Tamamen baştan** eğitim: ilgili klasördeki `checkpoint.pt`’yi sil veya `--auto-resume` verme.
- macOS’ta DataLoader sorunları yaşanmaması için çoğu zaman **`--workers 0`** iyi bir seçimdir.

Uzun karşılaştırma örneği:

```bash
.venv/bin/python main.py --compare --epochs 50 --seed 1 --batch-size 128 --auto-resume --workers 0
```

## Rapor ve sunum

Gövde metin taslağı (literatür/diyagram kaynak kodu): `report/RAPOR_TASLAK.md`. Tablo ve ölçüm özeti: `report/RAPOR_ICIN_NOTLAR.md`. **KTÜ teslim düzeni ve Word gövdesi:** `report/RAPOR_KTÜ_ADIMLAR.md`, `report/RAPOR_GOVD_WORD.md`. Sunum: `SUNUM.md`.