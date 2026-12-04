# ML Master 2.0

Tablo verisi için masaüstü analiz aracı: veri hazırlama, özellik mühendisliği, hipotez testleri,
görselleştirme ve model eğitimi tek pencerede.

## Kurulum ve çalıştırma

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Tkinter Python ile gelir. Linux'ta eksikse: `sudo apt install python3-tk`.
XGBoost, CatBoost ve TabPFN isteğe bağlıdır; kuruluysa model listesinde görünür.

Testler: `pip install pytest && pytest`

## Masaüstü uygulaması (Mac / Windows)

Uygulama, Python kurulumu gerektirmeyen bağımsız bir program olarak paketlenebilir.
PyInstaller başka işletim sistemi için derleme yapamaz; her sürüm kendi sisteminde derlenir.

### Yöntem 1: GitHub Actions (önerilen, Mac ve Windows bilgisayar gerekmez)

1. Projeyi bir GitHub deposuna yükleyin.
2. **Actions > Masaüstü uygulamasını derle > Run workflow** ile çalıştırın.
3. 10-15 dakika sonra çalışmanın sayfasındaki *Artifacts* bölümünden indirin:
   - `ML-Master-macOS-arm64` → Apple Silicon (M1-M4) için `.dmg`
   - `ML-Master-macOS-x86_64` → Intel Mac için `.dmg`
   - `ML-Master-Windows` → kurulum sihirbazı (`Setup.exe`) ve taşınabilir `.zip`

`v2.0.0` gibi bir etiket gönderirseniz (`git tag v2.0.0 && git push --tags`) dosyalar otomatik
olarak bir GitHub Release'e eklenir.

### Yöntem 2: Kendi bilgisayarınızda

```bash
# macOS
./packaging/build_mac.sh
# -> dist/ML Master.app ve dist/ML-Master-<sürüm>-macOS-<mimari>.dmg
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1
# -> dist\ML Master\ML Master.exe, taşınabilir zip
#    Inno Setup 6 kuruluysa ayrıca Setup.exe
```

XGBoost / CatBoost / TabPFN'i pakete dahil etmek için önce kurun, sonra derlemeden önce
`ML_MASTER_EXTRAS=1` ortam değişkenini ayarlayın. TabPFN, PyTorch nedeniyle paketi ~1 GB büyütür.

### İlk açılışta güvenlik uyarısı

Uygulama imzasız olduğu için:
- **macOS:** "geliştirici doğrulanamadı" uyarısı çıkar. Uygulamaya sağ tıklayıp **Aç** deyin
  (ya da Sistem Ayarları > Gizlilik ve Güvenlik > **Yine de aç**). Bir kez yapmanız yeterli.
- **Windows:** SmartScreen "Windows bilgisayarınızı korudu" der. **Ek bilgi > Yine de çalıştır**.

Bu uyarıları kaldırmak için kod imzalama gerekir: macOS'ta Apple Developer hesabı (yıllık
ücretli) ile imzalama + notarization, Windows'ta bir kod imzalama sertifikası.

### Notlar
- Paket boyutu ~200-250 MB (pandas, scikit-learn, scipy, matplotlib dahil).
- İlk açılış, matplotlib yazı tipi önbelleği oluşturulduğu için birkaç saniye uzun sürer.
- Hatalar `Yardım > Günlük dosyası` menüsünde gösterilen dosyaya yazılır.
- `"ML Master" --selftest` arayüz açmadan paketin bütünlüğünü kontrol eder (CI bunu kullanır).

## Klasör yapısı

```
main.py                        # başlatıcı
assets/                        # uygulama simgeleri (png, ico, icns)
packaging/                     # PyInstaller tanımı, Mac/Windows derleme betikleri, Inno Setup
.github/workflows/             # Mac + Windows otomatik derleme
ml_master/
├── app.py                     # giriş noktası (--selftest dahil)
├── core/                      # DataStore (Observer + geri alma), hata tipleri
├── utils/                     # Param tanımları, sütun tipi yardımcıları
├── preprocessing/             # dosya okuma/yazma, temizlik, inceleme görünümleri, sorgu
├── feature_engineering/       # FeatureOperation tabanı + 31 operasyon + kayıt tablosu
├── hypothesis/                # otomatik test seçimi ve etki büyüklüğü
├── visualization/             # PlotType tabanı + 18 grafik tipi + çoklu panel
├── models/                    # ModelSpec katalogu, Trainer, kümeleme, metrikler, teşhis grafikleri
└── ui/
    ├── main_window.py         # menü, sekmeler, durum çubuğu
    ├── context.py             # sayfalara enjekte edilen servisler, arka plan görevleri
    ├── pages/                 # her sekme bir sınıf
    └── widgets/               # ParamForm, DataTable, FigureView, diyaloglar
```

İş mantığı katmanları (`core`, `preprocessing`, `feature_engineering`, `hypothesis`,
`visualization`, `models`) Tkinter'a bağımlı değildir; ayrı olarak test edilebilir ve
başka bir arayüzden (ör. web) kullanılabilir.

## Tasarım desenleri

| Desen | Nerede | Neden |
|---|---|---|
| Observer | `DataStore.subscribe` | Veri değişince tüm sekmeler kendini günceller. |
| Memento | `DataStore` geçmişi | Her işlem geri alınabilir (Ctrl+Z). |
| Strategy | `FeatureOperation`, `PlotType`, temizlik/ölçekleme tabloları | Her yöntem kendi sınıfında; birbirini etkilemez. |
| Template Method | `FeatureOperation.apply` | Ad kontrolü ve kopyalama ortak, hesaplama alt sınıfta. |
| Factory + Registry | `ModelSpec.factory`, `ModelRegistry`, operasyon ve grafik kayıtları | Yeni model/grafik/operasyon eklemek için UI'a dokunmak gerekmez. |
| Bildirimsel form (`Param`) | `ParamForm` | Formlar parametre tanımından otomatik üretilir. |
| MVP benzeri ayrım | `ui/pages` ↔ servisler | Sayfalar sadece girdi toplar ve sonucu gösterir. |
| Bağımlılık enjeksiyonu | `AppContext` | Sayfalar global durum yerine bağlam nesnesini kullanır. |

## Genişletme

**Yeni özellik mühendisliği işlemi**: `feature_engineering/operations.py` içinde
`FeatureOperation`'dan türetin, `params`, `compute` ve isteğe bağlı `suggest_name` yazın,
`registry.py` listesine ekleyin.

**Yeni grafik**: `visualization/plots.py` içinde `PlotType`'tan türetin, `service.py` içindeki
`PLOT_TYPES` listesine ekleyin.

**Yeni model**: `models/catalog.py` içinde bir `ModelSpec` kaydedin. `params` elle giriş formunu,
`tuning` hiperparametre arama ızgarasını tanımlar.

## Kaydedilen modeli kullanma

Kaydedilen dosya; eksik değer doldurucu, ölçekleyici, one-hot kodlayıcı, model ve sınıf
etiketlerini birlikte içerir. Ham veriyle doğrudan tahmin yapılabilir:

```python
import joblib, pandas as pd
bundle = joblib.load("model.joblib")          # ml_master paketi import edilebilir olmalı
predictions = bundle.predict(pd.read_csv("yeni_veri.csv"))
```

## Eski sürüme göre değişiklikler

### Düzeltilen hatalar
- Kayan pencere (rolling) işlemine yanlışlıkla gömülmüş binning kodu her çalıştırmada hata veriyordu.
- Sorguda `=` operatörü sözlükte yoktu (`KeyError`); filtre sadece gruplama seçiliyken çalışıyordu ve
  sorgu sonucu veriyi kalıcı olarak değiştiriyordu.
- Polinom regresyon ve KNN elbow tanımsız `x_df_scaled` değişkeni yüzünden çöküyordu.
- TabPFN listede vardı ama hiç oluşturulmuyordu.
- `RandomizedSearchCV`'ye `param_grid` verildiği için randomized arama hiç çalışmıyordu.
- Kaydedilen model ölçekleyiciyi içermiyordu; yeni veride yanlış tahmin üretiyordu. Artık tüm
  ön işleme adımları pipeline içinde.
- Kümeleme grafiği DataFrame'i NumPy gibi dilimlediği için hata veriyordu; 2'den fazla özellikte
  PCA ile çiziliyor.
- Hipotez testinde sütunlar ayrı ayrı `dropna` edildiği için Pearson/Spearman uzunluk uyuşmazlığı
  veriyordu. Kolmogorov-Smirnov veriyi standartlaştırmadan normal dağılımla kıyaslıyordu.
- Yatay bar grafiği yanlış değişkeni okuyordu (`bar_type_var`).
- Sayfa her açıldığında widget'lar yeniden oluşturulup üst üste biniyordu (bellek sızıntısı).
- `tk.simpledialog` import edilmeden kullanılıyordu.
- `fillna(inplace=True)` zincirleme kullanımı yeni pandas sürümlerinde etkisizdi.
- Lojistik regresyon ROC kodu regresyon grafik fonksiyonunda kaldığı için hiç çalışmıyordu.
- Sınıflandırma grafiklerinde sınıf sayısı tüm veriden, ikili matris test setinden alındığı için
  test setinde eksik sınıf olduğunda ROC döngüsü indeks hatası veriyordu.

### Yeni özellikler
- **MLP** (sınıflandırma ve regresyon): katman yapısı, aktivasyon, optimizasyon, öğrenme oranı,
  L2, batch, epoch, erken durdurma. Öğrenme eğrisi grafiği ve hiperparametre araması dahil.
- Geri alma (son 15 işlem), sekmeler, durum çubuğu, klavye kısayolları.
- Eğitim arka planda çalışır; arayüz donmaz.
- Ölçekleyici seçimi (Standard / MinMax / Robust / yok).
- Çapraz doğrulamada fold dışı tahminlerle teşhis grafikleri.
- KNN için CV ile k araması, kümelemede silhouette ile otomatik k.
- Eğitim sonrası tahminleri veya küme etiketlerini veriye sütun olarak ekleme.
- Özellik mühendisliğinde önizleme, otomatik sütun adı ve 31 işlem (encoding çeşitleri,
  Box-Cox/Yeo-Johnson, qcut, grup istatistiği, metin işlemleri, tarih farkı vb.).
- Görselleştirmede 18 grafik tipi, palet, örnekleme, log eksen, PNG/SVG/PDF kaydetme ve çoklu panel.
- Hipotez testlerinde etki büyüklüğü (r, Cramér's V, Cohen's d, η²) ve eşit olmayan varyanslı
  ANOVA (Alexander-Govern).
