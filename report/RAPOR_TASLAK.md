# Dönem Projesi — Rapor taslağı (Word’e aktarılacak gövde metni)

Kapak ve içindekiler ayrı sayfada; gövde Times New Roman 12 pt, tek satır aralığı ile düzenlenecek. Öğrenci bilgileri ve tarihler kullanıcı tarafından doldurulacaktır.

---

## 1. Kullanılması planlanan algoritmalar ve yazılım mimarileri

### 1.1. Önerilen yöntemin geliştirilmesi/yeniden kullanımı

#### 1.1.1. Literatür ve aday yöntemler

Görüntü sınıflandırmasında derin konvolüsyonel ağlar (CNN) temel yaklaşımdır [1]. Donanım maliyeti ve güç tüketimi için tam hassasiyetli çarpmanın yerine yaklaşık veya düşük bit genişlikli temsil kullanımı araştırılmaktadır. İkili sinir ağlarında (BNN) ağırlıklar ve/veya aktivasyonlar \(\{-1,+1\}\) kümesine indirgenir; geriye yayılımda işaret fonksiyonunun türevsiz doğası nedeniyle düz geçiş tahmini (straight-through estimator, STE) yaygın olarak kullanılır [2][3]. XNOR-Net tarzı yaklaşımlar ikili ağırlık ve aktivasyonlarla XOR-benzeri verimli işlem perspefiti sunar [3]. Bu projede derin stokastik yapı ve yaklaşık hesaplama ders çerçevesiyle uyum için, **konvolüsyon katmanlarında ikili ağırlık + STE** ile sınırlı bir BNN çeşidi uygulanmış; dersteki DeepSCN öğretici dokümanındaki resmî tanımlar raporun nihai sürümünde aynı terminolojiyle eşlenecektir.

Aday yöntemler: (i) tam hassasiyetli CNN baseline, (ii) tüm konvolüsyon bloklarında ikili ağırlıklı CNN, (iii) ilk blokta tam hassasiyetli konvolüsyon, sonraki bloklarda ikili ağırlıklar (**hibrit**) — stabilite ile maliyet arasında ara nokta olarak değerlendirilir.

#### 1.1.2. Veri setleri

**CIFAR-10** [4]: 32×32 RGB, 10 sınıf, 50 000 eğitim ve 10 000 test görüntüsü. Küçük görüntü boyutu ve düşük çözünürlük, hızlı deney döngüsü ve metinle net raporlanabilir metrikler sağlar; sınıflandırma literatüründe yaygın kullanıldığı için sonuçların ölçütlenmesi kolaydır.

#### 1.1.3. Deney tasarımı ve performans ölçümü

Her yöntem için aynı protokol: aynı epoch sayısı, toplu iş boyutu, AdamW optimizasyonu, kosinüs öğrenme oranı zamanlaması ve sabit rastgele tohum. Ölçülen büyüklükler: test kümesinde en yüksek doğruluk, son epoch test doğruluğu, eğitim süresi (duvar saati), toplam eğitilebilir parametre sayısı. Karşılaştırma çıktıları `results/comparison.csv` içinde birleştirilir; eğri çizimi isteğe bağlıdır.

### 1.2. Yazılım çözümü

#### 1.2.1. Kullanım use-case çizeneği (Mermaid)

```mermaid
flowchart LR
  user[Araştirmaci]
  prep[Veri_indir_ve_yukle]
  build[Model_olustur]
  train[Egit]
  eval[Degerlendir]
  out[Sonuc_kaydet]
  user --> prep
  user --> build
  prep --> train
  build --> train
  train --> eval
  eval --> out
```

#### 1.2.2. Bileşen çizeneği

```mermaid
flowchart TB
  main[main_py]
  cfg[config]
  data[data]
  models[models_baseline_bnn]
  loop[train_eval]
  utils[utils]
  res[results_CSV_JSON]
  main --> cfg
  main --> data
  main --> models
  main --> loop
  main --> utils
  loop --> res
```

Teknoloji: Python 3, PyTorch, Torchvision (CIFAR-10), Matplotlib (isteğe bağlı grafik).

---

## 2. Özgünlük

Hibrit yapılandırma, **ilk görüntü özellik çıkarımında tam hassasiyet**, **arka konvolüsyon bloklarında ikili ağırlık** ile BNN’nin bazen zorlayıcı eğitim dinamiklerini hafifletmeyi hedefler; ölçülebilir hipotez: belirlenen mimaride hibrit yapılandırmanın tam BNN’ye göre test doğruluğunda bedel–kazanç ilişkisinin sayısal olarak raporlanması (sonuçlar `comparison.csv` ile desteklenecektir).

---

## 3. Proje takvimi

| Kilometre taşı | İçerik | Hedef tarih |
|----------------|--------|-------------|
| M1 | Literatür özeti ve protokolün dondurulması | … |
| M2 | Baseline çalışan eğitim ve test | … |
| M3 | BNN ve hibrit eğitim, `comparison.csv` | … |
| M4 | Rapor, diyagramlar, referans düzenleme | … |

---

## 4. Referanslar

[1] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, “Gradient-based learning applied to document recognition,” *Proc. IEEE*, 1998.  
[2] I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, Y. Bengio, “Binarized neural networks,” *NeurIPS*, 2016.  
[3] M. Rastegari, V. Ordonez, J. Redmon, A. Farhadi, “XNOR-Net: ImageNet classification using binary convolutional neural networks,” *ECCV*, 2016.  
[4] A. Krizhevsky, “Learning multiple layers of features from tiny images,” teknik rapor, 2009.

*(Rapor tesliminde IEEE veya APA stiline tam uyum için referans biçimi hocalık tarafından istenilen stile çekilecektir.)*
