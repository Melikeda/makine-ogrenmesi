# Müşteri Ayrılma Tahmini — Makine Öğrenmesi Ara Ödevi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Melikeda/makine-ogrenmesi/blob/main/assignments/machine-learning-midterm/churn_prediction.ipynb)

**Türkiye Yapay Zeka Akademisi — Makine Öğrenmesi Ara Ödevi**

Bu proje, Türkiye Yapay Zeka Akademisi Makine Öğrenmesi dersi kapsamında hazırlanmış ara ödev çalışmasıdır.

---

## Projenin Amacı

Sentetik müşteri verisi üzerinde temel bir makine öğrenmesi akışını uçtan uca uygulamak: veri inceleme, ön işleme, model eğitimi, doğrulama karşılaştırması ve test değerlendirmesi.

## Problem Tanımı

Bir telekom / abonelik hizmeti senaryosunda müşterilerin hizmetten ayrılıp ayrılmayacağını (`churn`) tahmin etmek istiyoruz.

| Hedef | Anlam |
|-------|-------|
| `churn = 0` | Müşteri kalır |
| `churn = 1` | Müşteri ayrılır |

Bu ikili sınıflandırma problemidir.

## Veri Seti

**Kaynak:** Eğitim amaçlı **sentetik** veri seti (`customer_churn_data.csv`).

Repository içindeki mevcut veri setleri (`musteri_verisi_ml_pratik.csv`, `oznitelik_muhendisligi_pratik.csv`) churn hedef değişkeni içermediği ve satır sayıları yetersiz olduğu için kullanılmamıştır.

| Özellik | Değer |
|---------|-------|
| Satır sayısı | 200 |
| Üretim yöntemi | Python + `numpy.random.default_rng(42)` |
| Churn oranı | %35 (70 ayrılır / 130 kalır) |
| Eksik değer | `gelir` (6), `abonelik_suresi` (4), `sehir` (4) |

Churn olasılığı; kısa abonelik süresi, yüksek destek talebi, düşük gelir ve Basic üyelik gibi faktörlerle mantıklı bir logit modeli üzerinden üretilmiştir. Veri gerçek müşteri kaydı değildir.

## Kullanılan Sütunlar

| Sütun | Tip | Açıklama |
|-------|-----|----------|
| `yas` | Sayısal | Müşteri yaşı |
| `gelir` | Sayısal | Aylık gelir (TL) |
| `abonelik_suresi` | Sayısal | Üyelik süresi (ay) |
| `destek_talebi_sayisi` | Sayısal | Son dönem destek talebi sayısı |
| `sehir` | Kategorik | İkamet şehri |
| `uyelik_tipi` | Kategorik | Basic / Standard / Premium |
| `churn` | Hedef | 0 = Kalır, 1 = Ayrılır |

## Üretilen Öznitelikler

| Öznitelik | Tanım | Olası Fayda |
|-----------|-------|-------------|
| `abonelik_yili` | `abonelik_suresi / 12` | Uzun süreli müşterilerin sadakat sinyali |
| `destek_talebi_var_mi` | `1` if `destek_talebi_sayisi > 0` else `0` | Destek ihtiyacı churn riskiyle ilişkili olabilir |
| `gelir_grubu` | Düşük / Orta / Yüksek (sabit eşikler) | Gelir segmentasyonu model ayrım gücünü artırabilir |

## Makine Öğrenmesi Akışı

1. Veri okuma / sentetik veri üretimi
2. Temel veri inceleme (boyut, tipler, eksik değer, sınıf dağılımı)
3. Öznitelik üretimi
4. Train (%60) / Validation (%20) / Test (%20) bölme (`stratify`, `random_state=42`)
5. `ColumnTransformer` + `Pipeline` ile ön işleme (median/most_frequent imputation, StandardScaler, OneHotEncoder)
6. Model eğitimi ve validation karşılaştırması
7. En iyi model seçimi (F1-score → Recall → Accuracy)
8. Test seti değerlendirmesi
9. Confusion matrix görselleştirmesi

Veri sızıntısı önlenmiştir: doldurma ve ölçekleme yalnızca train setinde `fit` edilir.

## Kullanılan Modeller

| Model | sklearn Sınıfı |
|-------|----------------|
| Logistic Regression | `LogisticRegression` |
| K-Nearest Neighbors | `KNeighborsClassifier` (k=5) |
| Decision Tree *(bonus)* | `DecisionTreeClassifier` (max_depth=5) |

## Değerlendirme Metrikleri

- Accuracy
- Precision (`zero_division=0`)
- Recall
- F1-score

**Model seçim kriteri:** Validation F1-score (eşitlikte Recall, ardından Accuracy).

## Dosya Yapısı

```
assignments/machine-learning-midterm/
├── churn_prediction.py       # Ana ML akışı
├── customer_churn_data.csv   # Sentetik veri seti
├── requirements.txt          # Bağımlılıklar
├── README.md                 # Bu dosya
└── confusion_matrix.png      # Test confusion matrix grafiği
```

## Kurulum

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

## Çalıştırma

**Google Colab:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Melikeda/makine-ogrenmesi/blob/main/assignments/machine-learning-midterm/churn_prediction.ipynb)

**Yerel:**

Proje kök dizininden:

```bash
python assignments/machine-learning-midterm/churn_prediction.py
```

## Örnek Çıktı

### Validation model karşılaştırması

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 0.7500 | 0.7000 | 0.5000 | 0.5833 |
| K-Nearest Neighbors | 0.7500 | 0.7000 | 0.5000 | 0.5833 |
| Decision Tree | 0.6000 | 0.3750 | 0.2143 | 0.2727 |

**Seçilen model:** Logistic Regression (validation F1-score birincil kriter)

### Test seti sonuçları (Logistic Regression)

| Metrik | Değer |
|--------|-------|
| Accuracy | 0.7250 |
| Precision | 0.6154 |
| Recall | 0.5714 |
| F1-score | 0.5926 |

**Confusion Matrix:**

```
[[21  5]
 [ 6  8]]
```

- 0 = Kalır, 1 = Ayrılır
- Satır: gerçek sınıf, Sütun: tahmin edilen sınıf

## Kısa Sonuç Yorumu

Validation aşamasında Logistic Regression ve K-Nearest Neighbors eşit F1-score (0.5833) elde etmiş; eşitlik kriterlerine göre Logistic Regression seçilmiştir. Decision Tree validation'da belirgin şekilde geride kalmıştır (F1: 0.2727).

Test setinde Logistic Regression Accuracy %72.5, F1-score 0.5926 ile makul bir performans göstermiştir. Precision (0.62), recall'dan (0.57) biraz yüksek; yanlış alarm oranı nispeten düşük olabilir. Sonuçlar sentetik veriye dayalı olduğundan gerçek dünya performansı için temkinli yorumlanmalıdır.

## Kaynak ve Eğitim Bilgisi

- **Kurum:** Türkiye Yapay Zeka Akademisi
- **Ders:** Makine Öğrenmesi
- **Ödev:** Ara Ödev — Müşteri Ayrılma Tahmini ile Temel Makine Öğrenmesi Akışı
- **Repository:** [Melikeda/makine-ogrenmesi](https://github.com/Melikeda/makine-ogrenmesi)
