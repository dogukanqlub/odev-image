import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.shared import Pt
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "KTU_Donem_Projesi_Raporu.docx"


def set_times_new_roman(style, size_pt: float = 12):
    font = style.font
    font.name = "Times New Roman"
    font.size = Pt(size_pt)
    r = style._element.get_or_add_rPr()
    rFonts = r.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), "Times New Roman")


def apply_body_style(doc: Document) -> None:
    normal = doc.styles["Normal"]
    set_times_new_roman(normal, 12)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    for lvl in range(1, 4):
        name = f"Heading {lvl}"
        if name in doc.styles:
            hs = doc.styles[name]
            set_times_new_roman(hs, 12)
            hs.font.bold = True
            hs.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def add_bold_paragraph(doc: Document, text: str) -> None:
    text = text.strip()
    if not text:
        return
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    p = doc.add_paragraph()
    for part in parts:
        if not part:
            continue
        run = p.add_run(part[2:-2] if part.startswith("**") else part)
        run.bold = part.startswith("**")
        run.font.name = "Times New Roman"
        run.font.size = Pt(12)
        r = run._element.get_or_add_rPr()
        rFonts = r.get_or_add_rFonts()
        rFonts.set(qn("w:ascii"), "Times New Roman")
        rFonts.set(qn("w:hAnsi"), "Times New Roman")


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            table.rows[ri + 1].cells[ci].text = val


def build() -> None:
    doc = Document()
    apply_body_style(doc)

    for line in [
        "KTÜ",
        "FEN BİLİMLERİ ENSTİTÜSÜ",
        "BİLGİSAYAR MÜHENDİSLİĞİ ANABİLİM DALI",
        "DERİN STOKASTİK YAPILANDIRMA AĞLARI TASARIMI",
        "İMGE VE VİDEO İŞLEME İÇİN MATEMATİKSEL MODELLER DERSİ DÖNEM PROJESİ RAPORU",
        "",
        "Öğrenci numarası, adı ve soyadı: [doldurun]",
        "E-posta: [doldurun]",
    ]:
        p = doc.add_paragraph(line)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        for run in p.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)

    doc.add_page_break()
    doc.add_heading("İçindekiler", level=1)
    p = doc.add_paragraph(
        "Word: Başvurular → İçindekiler → Otomatik Tablo 1 ekleyin. "
        "Aşağıdaki başlıklar 'Başlık 1/2/3' stilleriyle işaretlendi."
    )
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    doc.add_page_break()

    doc.add_heading("1. Kullanılması planlanan algoritmalar ve yazılım mimarileri", level=1)
    doc.add_heading("1.1. Önerilen yöntemin geliştirilmesi/yeniden kullanımı", level=2)
    doc.add_heading("1.1.1. Literatür taraması ve aday yöntemler", level=3)
    add_bold_paragraph(
        doc,
        "Görüntü sınıflandırmasında derin konvolüsyonel ağlar (CNN) yaygın bir temel yaklaşımdır [1]. "
        "Enerji ve donanım maliyeti nedeniyle tam hassasiyetli çarpım yerine düşük bit genişlikli veya ikili temsil kullanımı araştırılmaktadır. "
        "İkili sinir ağlarında (BNN) ağırlıklar −1/+1 gibi ayrık değerlere indirgenebilir; işaret fonksiyonunun geriye yayılımda türevsiz olması nedeniyle "
        "düz geçiş tahmini (straight-through estimator, STE) sık kullanılır [2]. XNOR-Net çizgisinde ikili ağırlık ve aktivasyonlarla verimli işlem perspektifi öne çıkarılmıştır [3]. "
        "Bu çalışmada derste işlenen yaklaşık hesaplama ve ikili temsil çerçevesine uygun olarak konvolüsyon bloklarında **ikili ağırlık + STE** içeren bir CNN çeşidi uygulanmıştır; "
        "derste kullanılan **DeepSCN Tutorial / ders materyali** ile terminoloji ve tanımların uyumlu tutulması gerekmektedir (**[Öğrenci: LMS veya resmi tutorial bağlantısını buraya ekleyin]**).",
    )
    add_bold_paragraph(
        doc,
        "**Aday yöntemler:** (i) tam hassasiyetli CNN (**baseline**), (ii) tüm konvolüsyon bloklarında ikili ağırlıklı CNN (**bnn**), "
        "(iii) ilk blokta tam hassasiyetli konvolüsyon, sonraki bloklarda ikili ağırlıklar (**hibrit**). "
        "Üçüncü seçenek, tam ikili ağın eğitim zorluğu ile doğruluk arasında ara bir yapı sunmayı amaçlar.",
    )

    doc.add_heading("1.1.2. Veri setleri", level=3)
    add_bold_paragraph(
        doc,
        "Bu projede temel veri kümesi **CIFAR-10** [4] seçilmiştir: 32×32 RGB görüntüler, 10 sınıf; 50 000 eğitim ve 10 000 test örneği bulunur. "
        "Küçük uzamsal çözünürlük ve yaygın kullanımı, deneyleri makul sürede tamamlamayı ve sonuçları literatürle karşılaştırmayı kolaylaştırır. "
        "Şablonda belirtildiği üzere raporda tanımlanan tüm veri kümelerinin kullanılması zorunlu değildir; bu çalışmada tek küme ile protokol sabit tutulmuştur.",
    )

    doc.add_heading("1.1.3. Deneyler ve performans ölçümü", level=3)
    add_bold_paragraph(
        doc,
        "Üç mimari için **aynı eğitim protokolü** uygulanmıştır: epoch sayısı 50, toplu iş boyutu 128, AdamW optimizasyonu (öğrenme oranı 0,001, ağırlık çökümü 5×10⁻⁴), "
        "kosinüs öğrenme oranı zamanlaması (dönem boyunca), sabit rastgele tohum (1), tam eğitim ve test döngüsü (batch sınırı yok). "
        "Ölçülen ana göstergeler: test kümesinde **en yüksek doğruluk**, **son epoch test doğruluğu**, **son epoch çapraz-duyarlık kaybı** ve **duvar saati süresi**; "
        "parametre sayısı üç yapı için aynı tutulmuştur.",
    )
    add_bold_paragraph(doc, "**Tablo 1.** CIFAR-10 üzerinde üç yapılandırmanın özeti (tek koşu).")
    add_table(
        doc,
        ["Model", "Epoch", "Batch", "lr", "Parametre", "En iyi test doğr.", "Son epoch test doğr.", "Süre (sn)"],
        [
            ["baseline", "50", "128", "0,001", "373834", "0,851", "0,8485", "≈ 5119,5"],
            ["bnn", "50", "128", "0,001", "373834", "0,7765", "0,7703", "≈ 3862,9"],
            ["hybrid", "50", "128", "0,001", "373834", "0,8341", "0,8341", "≈ 3860,0"],
        ],
    )
    doc.add_paragraph()
    add_bold_paragraph(doc, "**Tablo 2.** Son epoch test kaybı (örnek gösterge).")
    add_table(
        doc,
        ["Model", "Son epoch test kaybı"],
        [
            ["baseline", "≈ 0,437"],
            ["bnn", "≈ 0,665"],
            ["hybrid", "≈ 0,495"],
        ],
    )
    doc.add_paragraph()
    add_bold_paragraph(
        doc,
        "Özet yorum: Aynı parametre sayısı altında baseline en yüksek test doğruluğunu vermiştir. "
        "Tam ikili konvolüsyon yapılandırması (bnn) doğrulukta düşüş ve daha yüksek test kaybı göstermiştir. "
        "Hibrit yapılandırma bnn'ye göre belirgin iyileşme sağlamış, ancak baseline'ın gerisinde kalmıştır. "
        "Öğrenme eğrileri için üretilen görseller projede results/compare_*_seed1/curves.png dosyalarında saklanmıştır "
        "(**isteğe bağlı olarak raporda Şekil 3–5 veya tek birleşik şekil olarak sunulabilir**).",
    )

    doc.add_heading("1.2. Yazılım çözümü", level=2)
    doc.add_heading("1.2.1. Kullanım (use-case) çizeneği", level=3)
    add_bold_paragraph(
        doc,
        "Use-case akışı şöyledir: kullanıcı veriyi hazırlar (**torchvision** ile CIFAR-10 indirme/yükleme), modeli seçer (**baseline / bnn / hybrid**), "
        "eğitim döngüsünü çalıştırır, her epoch sonunda doğruluk/kayıp ölçer ve sonuçları **CSV/JSON** olarak kaydeder. "
        "Diyagram için RAPOR_TASLAK.md içindeki Mermaid kaynak kodu mermaid.live üzerinden PNG olarak dışa aktarılıp Word'de **Şekil 1** olarak kullanılmalıdır.",
    )
    doc.add_heading("1.2.2. Yazılım bileşen (component) çizeneği ve teknolojiler", level=3)
    add_bold_paragraph(
        doc,
        "Uygulama modülerdir: main.py giriş noktasıdır; config komut satırı bağımsız değişkenlerini okur; data veri yükleyicilerini kurar; "
        "models üç mimariyi üretir; train_eval eğitim ve değerlendirmeyi yürütür; çıktılar results/ altında toplanır. "
        "Diyagram için yine RAPOR_TASLAK.md içindeki ikinci Mermaid diyagramı PNG'ye çevrilerek Word'de **Şekil 2** olarak yerleştirilmelidir.",
    )
    add_bold_paragraph(
        doc,
        "**Kullanılan teknolojiler:** Python 3, PyTorch, Torchvision, Matplotlib (eğri çıktısı için).",
    )

    doc.add_heading("2. Özgünlük", level=1)
    add_bold_paragraph(
        doc,
        "Bu projede özgünlük iddiası, literatürde bilinen ikili konvolüsyon + STE yaklaşımının **doğrudan kopyasından** çok, **ders kapsamıyla uyumlu** şekilde "
        "üç yapılandırmanın **aynı protokol ve aynı parametre sayısı** ile karşılaştırılması ve özellikle **hibrit** mimarinin "
        "(ilk blok tam hassasiyet, sonraki bloklar ikili ağırlık) tam BNN ile baseline arasında **ölçülebilir bir ara performans** sunup sunmadığının sayısal olarak gösterilmesi üzerinedir (Tablo 1–2). "
        "Böylece \"maliyet–doğruluk\" tartışması tek bir küçük ölçekli mimari ailesi içinde somutlaştırılmış olur.",
    )

    doc.add_heading("3. Proje takvimi", level=1)
    add_bold_paragraph(doc, "**Tablo 3.** Kilometre taşları ([Öğrenci: tarihleri gerçek takvimine göre güncelle]).")
    add_table(
        doc,
        ["Kilometre taşı", "İçerik", "Hedef tarih"],
        [
            ["M1", "Literatür özeti ve deney protokolünün sabitlenmesi", "…"],
            ["M2", "Baseline eğitim ve doğrulama akışının çalışır hâle getirilmesi", "…"],
            ["M3", "BNN ve hibrit eğitimleri; birleşik karşılaştırma çıktısı", "…"],
            ["M4", "Rapor metni, diyagramlar ve referansların düzenlenmesi", "…"],
        ],
    )

    doc.add_heading("4. Referanslar", level=1)
    refs = [
        '[1] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, “Gradient-based learning applied to document recognition,” Proc. IEEE, 1998.',
        "[2] I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, Y. Bengio, “Binarized neural networks,” NeurIPS, 2016.",
        "[3] M. Rastegari, V. Ordonez, J. Redmon, A. Farhadi, “XNOR-Net: ImageNet classification using binary convolutional neural networks,” ECCV, 2016.",
        '[4] A. Krizhevsky, “Learning multiple layers of features from tiny images,” teknik rapor, University of Toronto, 2009.',
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        for run in p.runs:
            run.font.name = "Times New Roman"
            run.font.size = Pt(12)

    doc.add_paragraph(
        "(Referans biçimi teslim talimatına göre IEEE veya APA'ya çekilebilir.)"
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
