*(Bu dosya kapak ve içindekiler içermez; Word’de gövde olarak yapıştırılır. Başlıkları Word’de “Başlık 1 / Başlık 2” stiline çevir.)*

---

## 1. Kullanılması planlanan algoritmalar ve yazılım mimarileri

### 1.1. Önerilen yöntemin geliştirilmesi/yeniden kullanımı

#### 1.1.1. Literatür taraması ve aday yöntemler

Görüntü sınıflandırmasında derin konvolüsyonel ağlar (CNN) yaygın bir temel yaklaşımdır [1]. Enerji ve donanım maliyeti nedeniyle tam hassasiyetli çarpım yerine düşük bit genişlikli veya ikili temsil kullanımı araştırılmaktadır. İkili sinir ağlarında (BNN) ağırlıklar −1/+1 gibi ayrık değerlere indirgenebilir; işaret fonksiyonunun geriye yayılımda türevsiz olması nedeniyle düz geçiş tahmini (straight-through estimator, STE) sık kullanılır [2]. XNOR-Net çizgisinde ikili ağırlık ve aktivasyonlarla verimli işlem perspektifi öne çıkarılmıştır [3]. Bu çalışmada derste işlenen yaklaşık hesaplama ve ikili temsil çerçevesine uygun olarak konvolüsyon bloklarında **ikili ağırlık + STE** içeren bir CNN çeşidi uygulanmıştır; derste kullanılan **DeepSCN Tutorial / ders materyali** ile terminoloji ve tanımların uyumlu tutulması gerekmektedir (**[Öğrenci: LMS veya resmi tutorial bağlantısını buraya ekleyin]**).

**Aday yöntemler:** (i) tam hassasiyetli CNN (**baseline**), (ii) tüm konvolüsyon bloklarında ikili ağırlıklı CNN (**bnn**), (iii) ilk blokta tam hassasiyetli konvolüsyon, sonraki bloklarda ikili ağırlıklar (**hibrit**). Üçüncü seçenek, tam ikili ağın eğitim zorluğu ile doğruluk arasında ara bir yapı sunmayı amaçlar.

#### 1.1.2. Veri setleri

Bu projede temel veri kümesi **CIFAR-10** [4] seçilmiştir: 32×32 RGB görüntüler, 10 sınıf; 50 000 eğitim ve 10 000 test örneği bulunur. Küçük uzamsal çözünürlük ve yaygın kullanımı, deneyleri makul sürede tamamlamayı ve sonuçları literatürle karşılaştırmayı kolaylaştırır. Şablonda belirtildiği üzere raporda tanımlanan tüm veri kümelerinin kullanılması zorunlu değildir; bu çalışmada tek küme ile protokol sabit tutulmuştur.

#### 1.1.3. Deneyler ve performans ölçümü

Üç mimari için **aynı eğitim protokolü** uygulanmıştır: epoch sayısı 50, toplu iş boyutu 128, AdamW optimizasyonu (öğrenme oranı 0,001, ağırlık çökümü 5×10⁻⁴), kosinüs öğrenme oranı zamanlaması (dönem boyunca), sabit rastgele tohum (1), tam eğitim ve test döngüsü (batch sınırı yok). Ölçülen ana göstergeler: test kümesinde **en yüksek doğruluk**, **son epoch test doğruluğu**, **son epoch çapraz-duyarlık kaybı** ve **duvar saati süresi**; parametre sayısı üç yapı için aynı tutulmuştur.

**Tablo 1.** CIFAR-10 üzerinde üç yapılandırmanın özeti (tek koşu).

| Model | Epoch | Batch | lr | Parametre | En iyi test doğr. | Son epoch test doğr. | Süre (sn) |
|-------|-------|-------|-----|-----------|-------------------|----------------------|-----------|
| baseline | 50 | 128 | 0,001 | 373 834 | 0,851 | 0,8485 | ≈ 5119,5 |
| bnn | 50 | 128 | 0,001 | 373 834 | 0,7765 | 0,7703 | ≈ 3862,9 |
| hybrid | 50 | 128 | 0,001 | 373 834 | 0,8341 | 0,8341 | ≈ 3860,0 |

**Tablo 2.** Son epoch test kaybı (örnek gösterge).

| Model | Son epoch test kaybı |
|-------|----------------------|
| baseline | ≈ 0,437 |
| bnn | ≈ 0,665 |
| hybrid | ≈ 0,495 |

Özet yorum: Aynı parametre sayısı altında baseline en yüksek test doğruluğunu vermiştir. Tam ikili konvolüsyon yapılandırması (bnn) doğrulukta düşüş ve daha yüksek test kaybı göstermiştir. Hibrit yapılandırma bnn’ye göre belirgin iyileşme sağlamış, ancak baseline’ın gerisinde kalmıştır. Öğrenme eğrileri için üretilen görseller projede `results/compare_*_seed1/curves.png` dosyalarında saklanmıştır (**isteğe bağlı olarak raporda Şekil 3–5 veya tek birleşik şekil olarak sunulabilir**).

### 1.2. Yazılım çözümü

#### 1.2.1. Kullanım (use-case) çizeneği

Use-case akışı şöyledir: kullanıcı veriyi hazırlar (**torchvision** ile CIFAR-10 indirme/yükleme), modeli seçer (**baseline / bnn / hybrid**), eğitim döngüsünü çalıştırır, her epoch sonunda doğruluk/kayıp ölçer ve sonuçları **CSV/JSON** olarak kaydeder. Diyagram için `RAPOR_TASLAK.md` içindeki Mermaid kaynak kodu **mermaid.live** üzerinden PNG olarak dışa aktarılıp Word’de **Şekil 1** olarak kullanılmalıdır.

#### 1.2.2. Yazılım bileşen (component) çizeneği ve teknolojiler

Uygulama modülerdir: `main.py` giriş noktasıdır; `config` komut satırı bağımsız değişkenlerini okur; `data` veri yükleyicilerini kurar; `models` üç mimariyi üretir; `train_eval` eğitim ve değerlendirmeyi yürütür; çıktılar `results/` altında toplanır (özet tablo, epoch geçmişi, isteğe bağlı grafik ve kontrol noktası). Diyagram için yine `RAPOR_TASLAK.md` içindeki ikinci Mermaid diyagramı PNG’ye çevrilerek Word’de **Şekil 2** olarak yerleştirilmelidir.

**Kullanılan teknolojiler:** Python 3, PyTorch, Torchvision, Matplotlib (eğri çıktısı için).

---

## 2. Özgünlük

Bu projede özgünlük iddiası, literatürde bilinen ikili konvolüsyon + STE yaklaşımının **doğrudan kopyasından** çok, **ders kapsamıyla uyumlu** şekilde üç yapılandırmanın **aynı protokol ve aynı parametre sayısı** ile karşılaştırılması ve özellikle **hibrit** mimarinin (ilk blok tam hassasiyet, sonraki bloklar ikili ağırlık) tam BNN ile baseline arasında **ölçülebilir bir ara performans** sunup sunmadığının sayısal olarak gösterilmesi üzerinedir (Tablo 1–2). Böylece “maliyet–doğruluk” tartışması tek bir küçük ölçekli mimari ailesi içinde somutlaştırılmış olur.

---

## 3. Proje takvimi

**Tablo 3.** Kilometre taşları ([Öğrenci: tarihleri gerçek takvimine göre güncelle]).

| Kilometre taşı | İçerik | Hedef tarih |
|----------------|--------|-------------|
| M1 | Literatür özeti ve deney protokolünün sabitlenmesi | … |
| M2 | Baseline eğitim ve doğrulama akışının çalışır hâle getirilmesi | … |
| M3 | BNN ve hibrit eğitimleri; birleşik karşılaştırma çıktısı | … |
| M4 | Rapor metni, diyagramlar ve referansların düzenlenmesi | … |

---

## 4. Referanslar

[1] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, “Gradient-based learning applied to document recognition,” *Proc. IEEE*, 1998.

[2] I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, Y. Bengio, “Binarized neural networks,” *NeurIPS*, 2016.

[3] M. Rastegari, V. Ordonez, J. Redmon, A. Farhadi, “XNOR-Net: ImageNet classification using binary convolutional neural networks,” *ECCV*, 2016.

[4] A. Krizhevsky, “Learning multiple layers of features from tiny images,” teknik rapor, University of Toronto, 2009.

*(Referans biçimi teslim talimatına göre IEEE veya APA’ya çekilebilir.)*
