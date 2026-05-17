# KTÜ raporu — nasıl tamamlanır ve teslim edilir

Bu dosya **şablon düzeni + kurallar**. Gövde metni için **`report/RAPOR_GOVD_WORD.md`** ile birlikte, otomatik üretilmiş Word dosyası: **`report/KTU_Donem_Projesi_Raporu.docx`** (`report/build_report_docx.py` ile yeniden oluşturulabilir).

## Şablona göre yapı

| Şablonda | Bizde |
|----------|--------|
| Kapak | Word’de ayrı sayfa; başlıkları şablondan kopyala; **öğrenci no, ad-soyad, e-posta** sen doldurursun |
| İçindekiler | Word: **Başvurular → İçindekiler → Otomatik Tablo 1** (gövde başlıkları “Başlık 1 / Başlık 2” stilleriyle işaretlenmiş olmalı) |
| Gövde | `RAPOR_GOVD_WORD.md` içeriği (§1–4) |
| Referanslar | Aynı dosyanın §4’ü; metinde **[1]–[4]** ile çağrılmış örnekler var |

## Sayfa limiti (≤10 sayfa gövde)

Kapak ve içindekiler **sayılmıyor**. Kalan gövde için:

- §1.1.3 altına **bir tablo + kısa yorum** yeterli; üç `curves.png` hepsini basmak yerine **tek şekil** veya **yan yana küçük** kullan (sayfa tasarrufu).
- Literatürü uzatma; `RAPOR_GOVD_WORD.md` uzun gelirse önce **1.1.1** paragraflarından gereksiz tekrarı kes.

## Diyagramlar (Mermaid → Word)

Word Mermaid göstermez. `RAPOR_TASLAK.md` içindeki iki diyagram için:

1. [mermaid.live](https://mermaid.live) adresine kodu yapıştır  
2. PNG/SVG indir  
3. Word’de **Şekil 1–2** olarak yerleştir; altına tek satır başlık.

## Rakamların kaynağı

Özet tablo rakamları `report/RAPOR_ICIN_NOTLAR.md` ve `results/comparison.csv` ile uyumludur; Word tablosunu güncellersen iki kaynağı birlikte kontrol et.

### Word dosyasını yeniden üretmek

```bash
cd /path/to/odev-image
.venv/bin/pip install -r requirements.txt
.venv/bin/python report/build_report_docx.py
```

Çıktı: `report/KTU_Donem_Projesi_Raporu.docx`.

## Son kontrol listesi

- [ ] Kapak + içindekiler + sürekli sayfa numarası  
- [ ] TNR 12 pt, satır aralığı 1  
- [ ] Metindeki **[n]** ile Referanslar listesi uyumlu  
- [ ] DeepSCN/tutorial için **[ders materyali bağlantısı eklendi]** (şablonda istenen bağlantı — LMS’deki gerçek URL’yi sen yaz)  
- [ ] Takvim tablosunda tarihler gerçek takvimine göre dolduruldu  
