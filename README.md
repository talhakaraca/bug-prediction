# Effort-Aware Defect Prediction: Comparing TabPFN v2 with Simple Size-Based Rankings

YPZ5015 (Yazılım Test Sürecinin Optimizasyonu İçin Yapay Zekâ Yöntemleri) dersi proje çalışmasının kodu:
veri seti analizi ve araştırma makalesinin deneyleri. Bu repoda sadece kod, veri ve
kodun ürettiği sonuçlar vardır.

## Klasör yapısı

```
bug-prediction/
├── data/raw/                     Kaggle'dan indirilen ham veri (155 CSV, değiştirilmeden)
├── dataset-analysis/             Veri seti analizi (Ödev 1)
│   ├── odev1_veri_analizi.ipynb  Keşifsel ve istatistiksel veri analizi (notebook)
│   ├── figures/                  Notebook'un ürettiği şekiller (PNG)
│   └── results/                  Notebook'un ürettiği tablolar (CSV)
├── paper-code/                   Makale deneyleri: TabPFN v2 ile çabaya duyarlı hata tahmini (Ödev 2)
│   ├── data.py                   Ham tabloları okur, birleştirir ve metrik ailelerini tanımlar
│   ├── metrics.py                Klasik ve çabaya duyarlı ölçütler, sıralamalar
│   ├── experiment.py             TabPFN deneyleri; her test sınıfının olasılığını kaydeder
│   ├── analysis.py               Kat düzeyi ölçütler, istatistiksel testler ve şekiller
│   ├── results/                  Olasılıklar ve sonuç tabloları (CSV)
│   └── figures/                  Sonuç şekilleri (PNG)
├── requirements.txt              Gerekli Python paketleri
└── README.md
```

## Veri

*Bug Prediction Dataset* — D'Ambros, Lanza ve Robbes (MSR 2010; Empirical Software Engineering, 2012).
Kullanılan kopya: Kaggle, [`syedzubair/bug-prediction-dataset`](https://www.kaggle.com/datasets/syedzubair/bug-prediction-dataset).

`data/raw/` klasörü, Kaggle'dan indirilen arşivin içeriğini olduğu gibi içerir
(`data/raw/<sistem>/<sistem>/...`). Veriyi yeniden indirmek için:

```python
import kagglehub
path = kagglehub.dataset_download("syedzubair/bug-prediction-dataset")
# path klasörünün içeriğini data/raw/ altına kopyalayın
```

## Kurulum

```bash
git clone https://github.com/talhakaraca/bug-prediction.git
cd bug-prediction
pip install -r requirements.txt
```

TabPFN'i GPU ile çalıştırmak için PyTorch'u [pytorch.org](https://pytorch.org/get-started/locally/)
sayfasındaki CUDA'lı kurulum komutuyla kurun. Kod, GPU varsa onu kendiliğinden kullanır.

## Veri seti analizi (`dataset-analysis/`)

```bash
jupyter notebook dataset-analysis/odev1_veri_analizi.ipynb
```

Notebook'u açtıktan sonra *Kernel → Restart & Run All* ile baştan sona çalıştırın (yaklaşık 30 saniye).
Notebook ham veriyi proje kökündeki `data/raw/` klasöründen okur; şekilleri `dataset-analysis/figures/`,
tabloları `dataset-analysis/results/` klasörüne yeniden yazar.

## Makale deneyleri (`paper-code/`)

![Deney tasarımı](paper-code/figures/fig_experimental_design.png)

*Deney tasarımı (makaledeki Şekil 1). Bütün ayarlar aynı 250 test katını kullanır.*

```bash
python paper-code/experiment.py      # TabPFN deneyleri (GPU varsa onu kullanır)
python paper-code/analysis.py        # ölçütler, istatistiksel testler ve şekiller
```

- **Model:** TabPFN v2 (önceden eğitilmiş tablo modeli; hiperparametre ayarı gerektirmez). Ağırlıklar ilk
  çalıştırmada Hugging Face'ten indirilir; v2 için hesap gerekmez.
- **Karşılaştırma:** Eğitim gerektirmeyen üç sıralama: ManualUp (küçük sınıflar önce), ManualDown (büyük
  sınıflar önce) ve rastgele sıralama.
- **Deney ayarları:** Her sistemde 10 kez tekrarlanan tabakalı 5 katlı çapraz doğrulama (250 dış kat). Her
  katta 12 ayar çalışır: ana ayar (bütün veri ve 39 özellik), eğitim verisinin %10, %25 ve %50'si, ve dört
  metrik ailesinin her biri tek başına ya da çıkarılmış hâlde. Toplam 3.000 TabPFN çalıştırması yapılır.
- **Süre:** NVIDIA RTX 4070 ile yaklaşık 30 dakika. CPU'da çok daha uzun sürer.
- **Kullanılan sürümler:** tabpfn 10.3.0, PyTorch 2.11 (CUDA 12.6). GPU ve CPU sonuçları çok az farklı
  olabilir.
- `experiment.py` her katın olasılıklarını hemen `paper-code/results/predictions.csv.gz` dosyasına ekler. Çalışma
  yarıda kalırsa aynı komut kaldığı yerden sürer. Bütün sonuçları baştan üretmek için `predictions.csv.gz` ve
  `fit_times.csv` dosyalarını silin.
- Yalnızca bazı ayarlar ya da sistemler: `python paper-code/experiment.py --settings full --systems lucene`
- `analysis.py` şekilleri PDF ve PNG olarak kaydeder. Depoda yalnız PNG dosyaları tutulur (`.gitignore`).

### Sonuç dosyaları (`paper-code/results/`)

| Dosya | İçerik |
|---|---|
| `predictions.csv.gz` | Her ayar, sistem, tekrar ve kat için test sınıflarının hatalı olma olasılığı |
| `fit_times.csv` | Her çalıştırmanın eğitim sınıfı sayısı ve süresi (saniye) |
| `fold_metrics.csv` | Her ayar, kat ve sıralama için bütün ölçütler (kat düzeyi) |
| `summary.csv` | Ölçütlerin ortalaması, standart sapması ve düzeltilmiş %95 güven aralığı |
| `tests.csv` | Düzeltilmiş t testi (Nadeau–Bengio), Holm düzeltmesi ve Cliff δ |
| `fit_times_summary.csv` | Ayar ve sistem başına ortalama eğitim sınıfı sayısı ve ortanca süre |
| `size_dependence.csv` | Tahmin olasılığı ile LOC arasındaki ortalama Spearman korelasyonu (ayar ve sistem başına) |

Çabaya duyarlı ölçütlerin adındaki ek, ayarı gösterir: `(LOC)` LOC çabası ve CBS+ sıralaması,
`(LOC-prob)` LOC çabası ve yalnızca olasılığa göre sıralama, `(class)` sınıf başına sabit çaba.

`tests.csv` dosyasındaki `result` sütunu `a better`, `b better` ya da `tie` değerini alır (Holm düzeltmesinden
sonra p < 0,05). PII@20% için iyi ya da kötü yön olmadığından bu ölçütte `a higher` ve `b higher` yazılır.
